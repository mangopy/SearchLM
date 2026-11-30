"""CPU-only regression tests; model libraries and retrieval are mocked."""
import contextlib
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def stub(name, **attributes):
    value = types.ModuleType(name)
    value.__dict__.update(attributes)
    return value


def load_source(path, name, extra_stubs=None):
    dependencies = {
        'tqdm': stub('tqdm', tqdm=lambda values, **kwargs: values),
        'numpy': stub('numpy'),
        'vllm': stub('vllm', LLM=object, SamplingParams=object),
        'httpx': stub('httpx', main=None),
        'openai': stub('openai', OpenAI=object),
        'requests': stub('requests'),
        'rouge': stub('rouge', Rouge=object),
    }
    dependencies.update(extra_stubs or {})
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module


def load_supervised():
    return load_source('src/tuning/data/processors/supervised.py',
                       '_searchlm_tests.data.processors.supervised', {
        '_searchlm_tests.extras.constants': stub('constants', IGNORE_INDEX=-100),
        '_searchlm_tests.extras.logging': stub('logging', get_logger=logging.getLogger),
        'transformers': stub('transformers', PreTrainedTokenizer=object),
    })


class ChatTokenizer:
    """Simple token-per-character template with a nonempty default system."""
    def apply_chat_template(self, conversation, **kwargs):
        text = ''
        if conversation[0]['role'] != 'system':
            text += '<system>Default system instruction</system>'
        for message in conversation:
            text += f"<{message['role']}>{message['content']}</{message['role']}>"
        return list(text.encode())


class SupervisedEncodingTests(unittest.TestCase):
    def setUp(self):
        self.module = load_supervised()
        self.tokenizer = ChatTokenizer()
        self.messages = [
            {'role': 'user', 'content': 'Question'},
            {'role': 'assistant', 'content': '<THINK> query'},
            {'role': 'user', 'content': '<SEARCH> evidence'},
            {'role': 'assistant', 'content': 'answer'},
        ]

    def test_multiturn_uses_one_template_and_masks_user_turns(self):
        ids, labels = self.module._encode_supervised_example(self.tokenizer, self.messages, 10000)
        self.assertEqual(ids, self.tokenizer.apply_chat_template(self.messages))
        self.assertEqual(bytes(ids).decode().count('Default system instruction'), 1)
        target = bytes(token for token in labels if token != -100).decode()
        self.assertEqual(target, '<assistant><THINK> query</assistant><assistant>answer</assistant>')

    def test_last_answer_only_and_cutoff(self):
        ids, labels = self.module._encode_supervised_example(self.tokenizer, self.messages, 10000, True)
        self.assertEqual(bytes(token for token in labels if token != -100).decode(), '<assistant>answer</assistant>')
        short_ids, short_labels = self.module._encode_supervised_example(self.tokenizer, self.messages, len(ids)-3, True)
        self.assertEqual(short_ids, ids[:-3])
        self.assertEqual(short_labels, labels[:-3])

    def test_explicit_system_stays_in_context_and_out_of_labels(self):
        messages = [{'role': 'system', 'content': 'Custom instructions'}] + self.messages
        ids, labels = self.module._encode_supervised_example(self.tokenizer, messages, 10000)
        self.assertEqual(ids, self.tokenizer.apply_chat_template(messages))
        self.assertNotIn('Custom instructions', bytes(token for token in labels if token != -100).decode())

    def test_refuses_non_prefix_templates_instead_of_mislabeling(self):
        class NonPrefix(ChatTokenizer):
            def apply_chat_template(self, conversation, **kwargs):
                return super().apply_chat_template(conversation, **kwargs) + [999]
        with self.assertRaisesRegex(ValueError, 'prefixes'):
            self.module._encode_supervised_example(NonPrefix(), self.messages, 10000)


class WorkerTests(unittest.TestCase):
    def test_failed_example_stops_batch_with_query_context(self):
        worker = load_source('src/_inference.py', '_searchlm_worker_tests')
        rows = [{'query_id':'ok', 'question':'First?'}, {'query_id':'bad', 'question':'Second?'}]
        with patch.object(worker, '_inference', side_effect=[{'query_id':'ok'}, ValueError('retrieval failed')]):
            with self.assertRaisesRegex(RuntimeError, "query_id='bad'.*Second.*retrieval failed") as caught:
                worker.infer_examples(object(), rows)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_successful_batch_preserves_every_row(self):
        worker = load_source('src/_inference.py', '_searchlm_worker_success_tests')
        rows = [{'query_id':'a'}, {'query_id':'b'}]
        with patch.object(worker, '_inference', side_effect=lambda model, example:example):
            self.assertEqual(worker.infer_examples(object(), rows), rows)


WORKER_SOURCE = '''
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument('--model_name')
p.add_argument('--input_file')
p.add_argument('--output_file')
a = p.parse_args()
with open(a.input_file) as f:
    data = json.load(f)
if a.model_name == 'fail':
    print('worker failed intentionally', flush=True)
    sys.exit(7)
if a.model_name == 'fail-first':
    if os.environ['CUDA_VISIBLE_DEVICES'] == '0':
        sys.exit(7)
    time.sleep(30)
if a.model_name == 'missing':
    sys.exit(0)
if a.model_name == 'drop':
    data = data[:-1]
if a.model_name == 'reorder':
    data = data[::-1]
if a.model_name == 'corrupt':
    with open(a.output_file, 'w') as f:
        f.write('{invalid')
    sys.exit(0)
for row in data:
    row['device'] = os.environ['CUDA_VISIBLE_DEVICES']
    row['pythonpath'] = os.environ['PYTHONPATH']
    row['model'] = a.model_name
with open(a.output_file, 'w') as f:
    json.dump(data, f)
'''


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.module = load_source('src/inference.py', '_searchlm_launcher_tests')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.script = self.base / 'worker with spaces.py'
        self.script.write_text(textwrap.dedent(WORKER_SOURCE))
        self.module.global_log = str(self.base / 'logs')
        self.rows = [{'query_id':str(i)} for i in range(3)]

    def launch(self, model='model with spaces', devices=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.module.paralle_launch(model, str(self.script), self.rows, devices or ['0'])

    def test_success_preserves_order_and_limits_workers_to_nonempty_shards(self):
        output = self.launch(devices=['0','1','2','3'])
        self.assertEqual([row['query_id'] for row in output], ['0','1','2'])
        self.assertEqual([row['device'] for row in output], ['0','1','2'])
        self.assertTrue(all(row['model']=='model with spaces' for row in output))
        self.assertTrue(all(row['pythonpath'].split(os.pathsep)[0]==str(ROOT) for row in output))
        self.assertEqual(len(list((self.base/'logs').glob('*/raw.*.json'))), 3)

    def test_expands_home_and_uses_fresh_run_directories(self):
        self.module.global_log = '~/worker-cache'
        with patch.dict(os.environ, {'HOME':str(self.base)}):
            self.launch()
            self.launch()
        self.assertEqual(len(list((self.base/'worker-cache').glob('searchlm-*'))),2)

    def test_failed_worker_cannot_reuse_previous_success(self):
        self.launch()
        with self.assertRaisesRegex(RuntimeError,'status 7.*log'):
            self.launch('fail')

    def test_worker_failure_stops_remaining_workers(self):
        import time
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, 'status 7'):
            self.launch('fail-first', devices=['0', '1'])
        self.assertLess(time.monotonic() - start, 10)

    def test_missing_malformed_short_and_reordered_outputs_are_rejected(self):
        for mode in ['missing','corrupt','drop','reorder']:
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(RuntimeError,'Invalid worker output'):
                    self.launch(mode)

    def test_invalid_input_is_rejected_before_launch(self):
        with self.assertRaisesRegex(ValueError,'empty input'):
            self.module.paralle_launch('m',str(self.script),[],['0'])
        with self.assertRaisesRegex(ValueError,'device'):
            self.module.paralle_launch('m',str(self.script),self.rows,[])
        with self.assertRaisesRegex(ValueError,'query_id'):
            self.module.paralle_launch('m',str(self.script),[{}],['0'])


class Array:
    def __init__(self, values):
        self.values = values
    def tolist(self):
        return self.values


class WarmupTests(unittest.TestCase):
    def setUp(self):
        self.module = load_source('src/prepare/prepare.py', '_searchlm_prepare_tests')
        self.module.np = types.SimpleNamespace(array=lambda x:x,
            argmax=lambda rows,axis:Array([max(range(len(row)),key=row.__getitem__) for row in rows]))
        self.module.document_retrieval = lambda *args,**kwargs:['doc zero', 'doc one']
        self.module._eval_rouge = lambda reference, doc, metric:float(doc=='doc one')
        self.row = {'query_id':'q1', 'question':'Question?', 'answer':'Final answer',
                    'context':[['doc',['first fact','second fact']]],
                    'supporting_facts':[['doc',0],['doc',1]],
                    'traj':[{'content':'<Search 1> First query\n<Reference 1> [0]\n<Keyword 1> First fact\n<Final> Final answer'}]}

    def test_single_hop_builds_valid_final_turn_and_one_based_rank(self):
        all_rows, trajectories = self.module.hotpot_prepare([self.row])
        messages = trajectories[0]['messages']
        self.assertEqual([m['role'] for m in messages], ['user','assistant','user','assistant','user','assistant'])
        self.assertEqual(messages[1]['content'], '<THINK> First query')
        self.assertEqual(messages[3]['content'], '<RECORD> First fact\n<FINAL>')
        self.assertEqual(messages[-2]['content'], self.module.FINAL_SENTENCE.format(question='Question?'))
        self.assertEqual(messages[-1]['content'], 'Final answer')
        self.assertEqual(all_rows[1]['messages'][1]['content'],'[2]')
        self.assertIn('[2] doc one',all_rows[1]['messages'][0]['content'])
        self.assertTrue(all('content' in m for row in all_rows for m in row['messages']))

    def test_multihop_carries_fact_into_next_action(self):
        self.row['traj'][0]['content'] = self.row['traj'][0]['content'].replace('<Final> Final answer',
            '<Search 2> Second query\n<Reference 2> [1]\n<Keyword 2> Second fact\n<Final> Final answer')
        _, rows = self.module.hotpot_prepare([self.row])
        self.assertEqual(rows[0]['messages'][3]['content'], '<RECORD> First fact\n<THINK> Second query')
        self.assertEqual(rows[0]['messages'][-3]['content'], '<RECORD> Second fact\n<FINAL>')

    def test_bad_trajectory_is_reported_instead_of_dropped(self):
        self.row['traj'][0]['content'] = '<Search 1> Query\n<Reference 1> [0]'
        with self.assertRaisesRegex(RuntimeError,"query_id='q1'.*Missing supporting fact"):
            self.module.hotpot_prepare([self.row])

    def test_empty_input(self):
        self.assertEqual(self.module.hotpot_prepare([]),([],[]))


@unittest.skipUnless(os.environ.get('SEARCHLM_TEST_REAL_TOKENIZERS')=='1',
                     'Set SEARCHLM_TEST_REAL_TOKENIZERS=1 with cached Qwen/Mistral tokenizers')
class RealTokenizerTests(unittest.TestCase):
    def test_qwen_and_mistral_match_full_conversation_with_precise_targets(self):
        from transformers import AutoTokenizer
        module = load_supervised()
        messages = [{'role':'user','content':'Question?'},
                    {'role':'assistant','content':'<THINK> First query'},
                    {'role':'user','content':'<SEARCH> First evidence'},
                    {'role':'assistant','content':'<RECORD> A fact\n<THINK> Next query'},
                    {'role':'user','content':'<SEARCH> Second evidence'},
                    {'role':'assistant','content':'Final answer'}]
        for name in ['Qwen/Qwen2.5-7B-Instruct','mistralai/Mistral-7B-Instruct-v0.3']:
            with self.subTest(model=name):
                tokenizer = AutoTokenizer.from_pretrained(name,local_files_only=True)
                full = tokenizer.apply_chat_template(messages,return_dict=False,add_generation_prompt=False)
                ids,labels = module._encode_supervised_example(tokenizer,messages,10000)
                self.assertEqual(ids,full)
                targets = tokenizer.decode([token for token in labels if token!=-100])
                for expected in ['<THINK> First query','<RECORD> A fact','Final answer']:
                    self.assertIn(expected,targets)
                for excluded in ['Question?', '<SEARCH>', 'Second evidence', 'You are Qwen']:
                    self.assertNotIn(excluded,targets)
                _,last_labels = module._encode_supervised_example(tokenizer,messages,10000,True)
                last_targets = tokenizer.decode([token for token in last_labels if token!=-100])
                self.assertIn('Final answer',last_targets)
                self.assertNotIn('<THINK>',last_targets)
                self.assertNotIn('<SEARCH>',last_targets)


if __name__ == '__main__':
    unittest.main()

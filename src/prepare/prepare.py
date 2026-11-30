from src.instruction import *
import numpy as np
from src.utilize.utilize import *
from rouge import Rouge
import glob
from src.utilize.apis import *

def _eval_rouge(pred: str, answer: str, metric='rouge-l'):
    rouge = Rouge()
    return rouge.get_scores(pred, answer, avg=True)[metric]['f']

def hotpot_prepare(data):
    cleaner = TextNormalization()

    def _prepare(line):
        traj = line['traj'][-1]['content'].split('\n')
        traj = [t for t in traj if cleaner.is_search(t) or cleaner.is_reference(t) or cleaner.is_keyword(t) or cleaner.is_final(t)]
        messages = [{"role": "user", "content": PROMPT.format(task=line['question'])}]
        context = {c[0]: c[1] for c in line['context']}
        refs = [f'[{i}] ' + context[fact[0]][fact[1]].strip() for i, fact in enumerate(line['supporting_facts'])]
        i = 0
        rank = []
        previous_fact = None
        while i < len(traj):
            if cleaner.is_final(traj[i]):
                break
            if not cleaner.is_search(traj[i]):
                raise ValueError(f"Expected a search action, got {traj[i]!r}")
            query = cleaner.normalize(traj[i])
            i += 1
            indices = []
            while i < len(traj) and cleaner.is_reference(traj[i]):
                indices += extract_numbers_from_ordered_brackets(cleaner.normalize(traj[i]))
                i += 1
            if not indices or any(index < 0 or index >= len(refs) for index in indices):
                raise ValueError(f"Missing or invalid reference IDs for query {query!r}: {indices}")
            if i >= len(traj) or not cleaner.is_keyword(traj[i]):
                raise ValueError(f"Missing supporting fact for query {query!r}")
            fact = cleaner.normalize(traj[i])
            candidates = document_retrieval(query, k=20)
            if not candidates:
                raise ValueError(f"No retrieved documents for query {query!r}")
            scores = [[_eval_rouge(refs[index], doc, 'rouge-l') for doc in candidates] for index in indices]
            labels = np.argmax(np.array(scores), axis=1).tolist()

            action = f"{THINK_TOKEN} {query}"
            if previous_fact is not None:
                action = f"{FACT_TOKEN} {previous_fact}\n{action}"
            docs = ' '.join(f"[{label + 1}] {candidates[label]}" for label in labels)
            messages.append({"role": "assistant", "content": action})
            messages.append({"role": "user", "content": f"{SEARCH_TOKEN} {docs}"})
            # rank_instruction enumerates candidate documents starting at one.
            rank.append({"prompt": rank_instruction(question=query, candidates=candidates),
                         "response": ' > '.join(f'[{label + 1}]' for label in labels)})
            previous_fact = fact
            i += 1

        if previous_fact is None:
            raise ValueError("Trajectory contains no complete search step")
        messages.extend([
            {"role": "assistant", "content": f"{FACT_TOKEN} {previous_fact}\n{FINAL_TOKEN}"},
            {"role": "user", "content": FINAL_SENTENCE.format(question=line['question'])},
            {"role": "assistant", "content": line['answer']},
        ])
        return messages, rank

    results = []
    results_wo_rank = []
    for index, line in enumerate(tqdm(data)):
        try:
            messages, rank = _prepare(line)
        except Exception as exc:
            raise RuntimeError(
                f"Warmup preparation failed at input {index}, query_id={line.get('query_id')!r}, "
                f"question={line.get('question')!r}: {exc}"
            ) from exc
        results.append({"messages": messages})
        results_wo_rank.append({"messages": messages})
        results.extend({"messages": [{"role": "user", "content": item['prompt']},
                                     {"role": "assistant", "content": item['response']}]} for item in rank)
    return results, results_wo_rank



if __name__ == '__main__':
    files = glob.glob('/root/paddlejob/workspace/env_run/output/SearchAgent/data/warmup/hotpot/*.json')
    data = sum([json.load(open(file)) for file in files], [])
    results, results_wo_rank = hotpot_prepare(data)
    write_file(results, f'./hotpot-traj.all.{len(results)}.json')
    write_file(results_wo_rank, f'./hotpot-traj.wo-rank.{len(results_wo_rank)}.json')

"""
task
<QUERY> When was "Arthur's Magazine" first published?
<SEARCH> [0] da3/envs/LlamaTuning/bin/python -X pycache_prefix=/Users/shizhl/Library/Caches/JetBrains/PyCharm2024.3/cpython-c

<FACT> 1844
<QUERY> When was "First for Women" first published?
<SEARCH> [0] da3/envs/LlamaTuning/bin/python -X pycache_prefix=/Users/shizhl/Library/Caches/JetBrains/PyCharm2024.3/cpython-c

<FACT> 1989
<Final>
<SEARCH> end search. please give the final answer to the input question: {question} 

"""
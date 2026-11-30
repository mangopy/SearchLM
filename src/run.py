import os
from pathlib import Path
import sys

# Support the documented `python src/run.py` and torchrun entry points.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def set_seed(seed: int):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if using multiple gpus
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    procedure = os.environ.get("PROCEDURE")
    if procedure in ("align", "sft"):
        from src.tuning import train

        train(_type=procedure)
    elif procedure in ("formate", "inference", "entropy", "reward"):
        from src import inference

        getattr(inference, procedure)()
    else:
        raise ValueError(
            f"Unknown PROCEDURE {procedure!r}; expected align, sft, formate, "
            "inference, entropy, or reward."
        )


if __name__ == "__main__":
    main()

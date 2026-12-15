"""Fix every random source we use. Call at the start of each run, and again after models are loaded."""

from __future__ import annotations

import os
import random
import sys


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    # torch is seeded only once something has loaded it: importing it here costs ~5 s on runs
    # (BM25, extractive, tests) that never touch it. Callers that load models call set_seed again after.
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

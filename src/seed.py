import os, random
import numpy as np

def set_seed(seed: int = 42, deterministic_torch: bool = True):
    """
    Set seeds for Python, NumPy, and (optionally) PyTorch/CUDA to improve reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # DataLoader determinism
        g = torch.Generator()
        g.manual_seed(seed)
        # Save a helper to use in DataLoaders
        set_seed.torch_generator = g  # attach for reuse

        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


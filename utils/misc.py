import random
import numpy as np
import torch


pytorch_version_tuple = tuple(map(int, torch.__version__.split('+')[0].split(".")[:3]))


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

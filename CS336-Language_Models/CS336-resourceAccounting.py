import math

import torch
import torch.nn.functional as F


def construct_matrix():
    x = torch.zeros(4, 8)
    assert x.dtype == torch.float32
    assert x.numel() == 4 * 8
    assert x.element_size() == 4
    assert get_memory_usage(x) == 4 * 8 * 4
    print(x)
    y = torch.zeros(4,8, dtype=torch.float16)
    print(y)

def tensors_on_gpus():
    x = torch.zeros(32, 32) #by default tensors are stored in CPU memory
    print(x.device)
    x = x.cuda() # move to GPU:- wont work on mac because device is not compatible with GPu
    print(x.device)

# compute accounting with tensors




def get_memory_usage(x: torch.Tensor):
    return x.numel() * x.element_size()

if __name__ == "__main__":
    #tensors_on_gpus()
    print(torch.__version__)
    print(torch.cuda.is_available())




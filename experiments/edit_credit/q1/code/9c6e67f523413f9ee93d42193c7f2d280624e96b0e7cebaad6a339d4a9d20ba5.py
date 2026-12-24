import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, height, width):
    row = tl.program_id(0)
    cols = tl.arange(0, width)
    x = tl.load(x_ptr + row * width + cols)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    result = tl.exp(s)
    tl.store(out_ptr + row * width + cols, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        height, width = x.shape[1], x.shape[2]
        grid = (x.shape[0] * height,)
        _softmax_exp_kernel[grid](x, out, height, width)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, width, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * width + cols, tl.exp(s), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        width = x.shape[-1]
        rows = x.numel() // width
        _softmax_exp_kernel[(rows,)](x, out, width, BLOCK_W=triton.next_power_of_2(width))
        return out

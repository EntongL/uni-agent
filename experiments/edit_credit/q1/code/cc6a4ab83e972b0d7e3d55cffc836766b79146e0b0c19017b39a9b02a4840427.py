import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_logsoftmax_kernel(x_ptr, out_ptr, width, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=float('-inf'))
    t = tl.math.tanh(x)
    t_max = tl.max(t, axis=0)
    shifted = t - t_max
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=0)
    result = shifted - tl.log(sum_exp)
    tl.store(out_ptr + row * width + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        width = x.shape[-1]
        rows = x.numel() // width
        BLOCK_W = triton.next_power_of_2(width)
        _tanh_logsoftmax_kernel[(rows,)](x, out, width, BLOCK_W=BLOCK_W)
        return out

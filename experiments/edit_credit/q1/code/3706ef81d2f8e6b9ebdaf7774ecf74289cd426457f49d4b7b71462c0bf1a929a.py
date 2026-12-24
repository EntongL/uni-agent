import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_diag_kernel(X, OUT, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < width
    x = tl.load(X + row * width + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    diag_idx = tl.minimum(row, width - 1)
    x_diag = tl.load(X + row * width + diag_idx)
    exp_diag = tl.exp(x_diag - x_max)
    out = tl.log(exp_diag) - tl.log(sum_exp)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, width = x.shape[0], x.shape[1]
        out = torch.empty(width, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(width)
        _log_softmax_diag_kernel[(rows,)](x, out, width, BLOCK=BLOCK)
        return out

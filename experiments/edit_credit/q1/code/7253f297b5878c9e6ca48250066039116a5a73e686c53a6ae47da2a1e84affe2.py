import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gt_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    total = tl.sum(exp, axis=0)
    result = (exp / total) > 0.5
    tl.store(out_ptr + row * n_cols + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_cols = x.shape[-1]
        rows = x.numel() // n_cols
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_gt_kernel[(rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out

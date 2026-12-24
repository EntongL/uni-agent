import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gt_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    total = tl.sum(exp, axis=0)
    result = (exp / total) > 0.5
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        rows, cols = x.shape[0], x.shape[1]
        BLOCK = triton.next_power_of_2(cols)
        _softmax_gt_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out

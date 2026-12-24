import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gt_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    result = tl.where(exp / tl.sum(exp, axis=0) > 0.5, 1.0, 0.0)
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.shape[-1]
        rows = x.numel() // N
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_gt_kernel[(rows,)](x, out, N, BLOCK_N=BLOCK_N)
        return out

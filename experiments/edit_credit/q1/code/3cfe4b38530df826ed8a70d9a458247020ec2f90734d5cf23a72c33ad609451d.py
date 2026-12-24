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
    e = tl.exp(x)
    p = e / tl.sum(e, axis=0)
    out = (p > 0.5).to(Out.dtype.element_ty)
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.shape[-1]
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_gt_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out

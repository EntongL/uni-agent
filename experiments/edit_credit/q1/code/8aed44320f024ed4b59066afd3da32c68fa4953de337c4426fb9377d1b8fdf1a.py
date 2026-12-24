import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # x is (M, N), dim=0. For each column j: amax over rows, then softmax over rows.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    mask = rows < N
    vals = tl.load(x_ptr + rows * N + j, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    # softmax over the (single) amax value along dim 0 -> exp(0)/1 = 1
    e = tl.exp(vals - m)
    s = tl.sum(e, axis=0)
    result = e / s
    tl.store(out_ptr + rows * N + j, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(M)
        _amax_softmax_kernel[(N,)](x, out, N, BLOCK_N=BLOCK_N)
        return out

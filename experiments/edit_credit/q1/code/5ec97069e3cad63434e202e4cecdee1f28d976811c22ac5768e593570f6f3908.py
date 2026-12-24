import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(X, Out, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base = X + pid * N
    row_min = tl.full((), float("inf"), dtype=X.dtype.element_ty)
    for n0 in range(0, N, BLOCK_N):
        offs = n0 + offs_n
        m = offs < N
        vals = tl.load(base + offs, mask=m, other=float("inf"))
        row_min = tl.minimum(row_min, tl.min(vals))
    sig = tl.sigmoid(row_min)
    tl.store(Out + pid, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _min_sigmoid_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out

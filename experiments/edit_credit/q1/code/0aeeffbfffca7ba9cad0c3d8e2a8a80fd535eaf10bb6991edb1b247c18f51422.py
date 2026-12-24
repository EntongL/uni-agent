import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_lor_canonical_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bm = tl.arange(0, BLOCK_M)
    bn = tl.arange(0, BLOCK_N)
    om = pid_m * BLOCK_M + bm
    on = pid_n * BLOCK_N + bn
    rmask = (om[:, None] < M) & (on[None, :] < N)
    rm = om[:, None]
    cn = on[None, :]
    rv = tl.load(X + rm * N + cn, mask=rmask, other=0.0)
    cv = tl.load(X + cn * N + rm, mask=rmask, other=0.0)
    # canonical relu: value == 0.0 exactly when input <= 0; else input.
    rv = tl.where(rv > 0.0, rv, 0.0)
    cv = tl.where(cv > 0.0, cv, 0.0)
    # canonical non-zero predicate (strict != 0.0): zero==zero is False here.
    a = rv != 0.0
    b = cv != 0.0
    res = a | b
    tl.store(Out + rm * N + cn, res, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x2 = x.float().contiguous()
        M = x2.shape[0]
        N = x2.shape[1]
        out = torch.empty((M, N), device=x2.device, dtype=torch.bool)
        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _relu_lor_canonical_kernel[grid](x2, out, M, N, BLOCK_M=BM, BLOCK_N=BN)
        return out

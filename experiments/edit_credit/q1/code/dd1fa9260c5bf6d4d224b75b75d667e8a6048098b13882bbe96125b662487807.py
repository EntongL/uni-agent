import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(
    X,
    MASK,
    OUT,
    threshold,
    N: tl.constexpr,
    C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + pid * N + offs)

    # ---- torch.ge(x, threshold) ----
    tl.store(MASK + pid * N + offs, x >= threshold)

    # ---- stable ascending argsort, rank via chunked (N x C) compares ----
    # rank[i] = #j with x[j] < x[i]  +  #j with x[j] == x[i] and j < i.
    # Process j in chunks of C so the working set stays N x C (fits local buffer).
    rank = tl.zeros((N,), tl.int32)
    for c in range(N // C):
        jbase = c * C
        jc = tl.arange(0, C)
        jval = jbase + jc                              # (C,) original column index
        xj = tl.load(X + pid * N + jbase + jc)         # (C,)
        xv = x[:, None]                                # (N, 1)
        iv = offs[:, None]                             # (N, 1)
        xjt = xj[None, :]                              # (1, C)
        jvt = jval[None, :]                            # (1, C)
        below = (xjt < xv) | ((xjt == xv) & (jvt < iv))  # (N, C) bool
        rank += tl.sum(below.to(tl.int16), 1).to(tl.int32)

    # scatter: sorted position rank[i] receives the original index i
    tl.store(OUT + pid * N + rank, offs.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        mask = torch.empty((M, N), device=x.device, dtype=torch.bool)
        sorted_indices = torch.empty((M, N), device=x.device, dtype=torch.int64)

        _ge_argsort_kernel[(M,)](
            x, mask, sorted_indices, float(self.threshold), N, 32
        )

        return mask, sorted_indices

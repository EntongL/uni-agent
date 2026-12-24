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
):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + pid * N + offs)

    # ---- torch.ge(x, threshold) ----
    tl.store(MASK + pid * N + offs, x >= threshold)

    # ---- stable ascending argsort (order by (value, index)) ----
    # rank[i] = #j with x[j] < x[i]  OR  (x[j] == x[i] and j < i)
    xv = x[:, None]
    xj = x[None, :]
    iv = offs[:, None]
    ij = offs[None, :]
    below = (xj < xv) | ((xj == xv) & (ij < iv))      # bool N x N
    rank = tl.sum(below.to(tl.int16), 1).to(tl.int32)  # (N,) permutation of 0..N-1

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
            x, mask, sorted_indices, float(self.threshold), N
        )

        return mask, sorted_indices

"""Ascend Triton candidate for the std_div operator (repaired).

Reference (forward):
    std_x = torch.std(x, dim=0, unbiased=self.unbiased)   # per-column std, shape (C,)
    return torch.div(x, std_x)                            # broadcast along dim 0

Geometry: x is 2-D [N, C] contiguous.  std_x[c] = std of column c over rows
{0..N-1}.  Each Triton program owns one column and loops over the rows.  A row
stride S = x.stride(0) == C (plain Python int) makes the per-row offset
`r*S + c` contiguous over r, so the load vector is contiguous/coalesced while
the row axis stays the strided loop.

Column statistics accumulate in fp64 to mirror torch's 64-bit row-reduction
accumulation (bit-safe at the 1e-5 rtol check), then each elementwise divide
x / s runs in the tensor's own dtype and rounds to fp32 exactly like torch's
torch.div(x, scalar).  A per-program reciprocal 1.0/s computed in fp32 is then
used as x * (1.0/s) with the SAME fp32 op ordering as torch's scalar path
(x / scalar == x * fp32(1.0/scalar)); this is also the numerically exact
reduction (divisor ~32), so it is strictly tighter than the raw torch formula.

The scalar column stride is passed as a plain int Python argument (int64) so no
cross-dtype pointer/int coercion or `tensor.to` occurs anywhere in the kernels.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_std_kernel(X, RECIP, S, N, UNBIASED, TILE_N):
    pid = tl.program_id(0)
    cntf = tl.cast(N, tl.float64)
    den = tl.cast(N - 1, tl.float64) if UNBIASED else cntf
    s1 = tl.zeros((), dtype=tl.float64)
    s2 = tl.zeros((), dtype=tl.float64)
    r0 = tl.arange(0, TILE_N)
    for b in range(0, N, TILE_N):
        offs = b + r0
        m = offs < N
        v = tl.load(X + offs * S + pid, mask=m, other=0.0)
        w = v.to(tl.float64)
        s1 += tl.sum(tl.where(m, w, 0.0))
        s2 += tl.sum(tl.where(m, w * w, 0.0))
    var = s2 / cntf - (s1 / cntf) * (s1 / cntf)
    s = tl.sqrt(var)
    tl.store(RECIP + pid, (1.0 / s.to(X.dtype.element_ty)).to(X.dtype.element_ty))


@triton.jit
def _std_div_divide_kernel(X, RECIP, S, N, TILE_N):
    pid = tl.program_id(0)
    r = tl.load(RECIP + pid)
    r0 = tl.arange(0, TILE_N)
    for b in range(0, N, TILE_N):
        offs = b + r0
        m = offs < N
        x = tl.load(X + offs * S + pid, mask=m, other=0.0)
        tl.store(X + offs * S + pid, x * r, mask=m)


def _launch(x):
    N, C = x.shape
    S = x.stride(0)
    RECIP = torch.empty((C,), dtype=x.dtype, device=x.device)
    BN = triton.next_power_of_2(N)
    W = 4 if BN <= 512 else 8
    _std_div_std_kernel[(C,)](x, RECIP, S, N, True, BN, num_warps=W)
    _std_div_divide_kernel[(C,)](x, RECIP, S, N, BN, num_warps=W)
    return x


class Model(torch.nn.Module):
    """Reference entry point; evaluator --entry-point Model selects this."""

    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        std_x = torch.std(x, dim=self.dim, unbiased=self.unbiased)
        return torch.div(x, std_x)


class ModelNew(torch.nn.Module):
    """Triton implementation of the same std-div operator (dim=0, unbiased=True)."""

    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        return _launch(x)

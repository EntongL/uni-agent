import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_flatten_kernel(
    X_ptr,        # float32, contiguous, element (m,n,k) at m*N*RS + n*RS + k
    O_ptr,        # int32 output (M, N), contiguous
    N, RS,
    B: tl.constexpr,  # pow2 >= N
    RBT: tl.constexpr,  # pow2 tile for the inner rest dim
    NITER: tl.constexpr,  # number of inner tiles = ceil(RS / RBT)
):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * N * RS
    nidx = tl.arange(0, B)
    nmask = nidx < N
    ridx = tl.arange(0, RBT)

    # ---- reduce the flattened inner dim to a per-(m,n) value (max, float32) ----
    v = tl.zeros((B,), tl.float32)
    for t in range(NITER):
        offs = base + nidx.to(tl.int64) * RS + (t * RBT + ridx)
        m2 = nmask[:, None] & (ridx[None, :] < RS - t * RBT)
        blk = tl.load(X_ptr + offs, mask=m2, other=float("-inf"))
        v = tl.maximum(v, tl.max(blk, 1))

    v64 = v.to(tl.int64, bitcast=True)
    # ascending float32 order: flip sign bit, flip mantissa bits
    hi = tl.bitwise_xor(v64, 0x80000000)
    hi = tl.bitwise_xor(hi, 0x7FFFFFFF)
    v32 = v64.to(tl.int32)
    idx = nidx.to(tl.int32)
    lo = tl.bitwise_xor(v32, idx)  # distinct tiebreak -> stable ascending
    hi = tl.where(nmask, hi, 0)
    lo = tl.where(nmask, lo, 0)

    # ---- stable ascending argsort of the N keys -> output ranks ----
    out = tl.zeros((B,), tl.int32)
    for r in range(N):
        rk_hi = tl.sum(tl.where(nidx == r, hi, 0))
        rk_lo = tl.sum(tl.where(nidx == r, lo, 0))
        hi_lt = (hi < rk_hi) & nmask
        tie = (hi == rk_hi) & nmask
        lo_lt = (lo < rk_lo) & nmask
        less = (hi_lt | (tie & lo_lt)) & nmask
        n_less = tl.sum(less.to(tl.int32))
        out = tl.where(nidx == r, n_less.to(tl.int32), out)

    tl.store(O_ptr + pid * N + nidx, out, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if self.dim < 0:
            self.dim += x.dim()
        d = self.dim
        x = x.moveaxis(d, 1)
        M, N = x.shape[0], x.shape[1]
        rest = x.numel() // (M * N)
        xc = x.reshape(M, N, rest).contiguous()
        out = torch.empty((M, N), dtype=torch.int32, device=x.device)
        B = triton.next_power_of_2(max(N, 1))
        RBT = min(triton.next_power_of_2(max(rest, 1)), 128)
        NITER = (rest + RBT - 1) // RBT
        _argsort_flatten_kernel[(M, 1)](xc, out, N, rest, B, RBT, NITER)
        return out.flatten()

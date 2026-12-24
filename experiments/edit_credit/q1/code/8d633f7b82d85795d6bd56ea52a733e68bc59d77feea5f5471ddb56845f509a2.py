import torch
import triton
import triton.language as tl


# ============================================================================
# transpose(x, d1, d2) then cumsum(out, dim=d2)
#
# FAST PATH  (d1 == 0, d2 == 1, input (M, N)):
#   out[j, i] = sum_{i'<=i} x[i', j]
#   Load tile (ROWS=i, COLS=j); transpose via strided read / transposed store;
#   inclusive scan over contiguous dim0 axis = tl.cumsum(vals, 0).
#
# GENERAL PATH (any distinct d1, d2, ndim>=2):
#   out = transpose(x, d1, d2); cumsum(out, dim=d2)
#   out_flat[flat_j, i] = sum_{i'<=i} xt_flat[flat_i', j]
#   tile (ROWS=flat_i, COLS=flat_j); transpose via transposed store;
#   inclusive scan over contiguous flat_i axis = tl.cumsum(vals, 0).
# ============================================================================
@triton.jit
def _tcumsum_fast(Xp, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    i_off = pid_m * BM + tl.arange(0, BM)   # axis0 = dim0 (i)
    j_off = pid_n * BN + tl.arange(0, BN)   # axis1 = dim1 (j)
    m_mask = i_off < M
    n_mask = j_off < N
    vals = tl.load(Xp + i_off[:, None] * N + j_off[None, :],
                   mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    incl = tl.cumsum(vals, 0)               # inclusive prefix over dim0
    tl.store(Op + j_off[None, :] * M + i_off[:, None], incl,
             mask=n_mask[None, :] & m_mask[:, None])


@triton.jit
def _tcumsum_flat(Xp, Op, R, L, BL: tl.constexpr, BR: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_l = tl.program_id(1)
    i_off = pid_r * BL + tl.arange(0, BL)   # axis0 = flat_i (reduction axis)
    j_off = pid_l * BR + tl.arange(0, BR)   # axis1 = flat_j
    r_mask = i_off < R
    l_mask = j_off < L
    vals = tl.load(Xp + i_off[:, None] * L + j_off[None, :],
                   mask=r_mask[:, None] & l_mask[None, :], other=0.0)
    incl = tl.cumsum(vals, 0)               # inclusive prefix over flat_i
    tl.store(Op + j_off[None, :] * R + i_off[:, None], incl,
             mask=l_mask[None, :] & r_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def _next_pow2(self, v):
        return max(1, triton.next_power_of_2(max(1, int(v))))

    def forward(self, x):
        nd = x.ndim
        x0 = x.contiguous()
        dt = x0.dtype
        device = x0.device
        d1 = self.dim1
        d2 = self.dim2

        # ---- fast path: (M,N), d1=0, d2=1 ---------------------------------
        if nd == 2 and d1 == 0 and d2 == 1:
            M, N = x0.shape
            out = torch.empty((N, M), device=device, dtype=dt)
            BM = self._next_pow2(M) if M % 32 else 32
            BN = self._next_pow2(N) if N % 32 else 32
            _tcumsum_fast[(M // BM, N // BN)](x0, out, M, N, BM, BN)
            return out

        # ---- generic: permute + flat transpose-cumsum ----------------------
        perm = list(range(nd))
        if d1 != d2:
            perm[d1], perm[d2] = perm[d2], perm[d1]
        xt = x0.permute(perm).contiguous()

        if nd == 2:
            R, L = xt.shape
            out = torch.empty((L, R), device=device, dtype=dt)
            BL = self._next_pow2(R) if R % 32 else 32
            BR = self._next_pow2(L) if L % 32 else 32
            _tcumsum_flat[(R // BL, L // BR)](xt, out, R, L, BL, BR)
            return out

        # ndim >= 3: out shape == xt shape; flat transpose-cumsum over axis0
        flat_in = xt.reshape(-1, xt.shape[-1])
        R = flat_in.shape[0]
        L = flat_in.shape[1]
        flat_out = torch.empty((L, R), device=device, dtype=dt)
        BL = self._next_pow2(R) if R % 32 else 32
        BR = self._next_pow2(L) if L % 32 else 32
        _tcumsum_flat[(R // BL, L // BR)](flat_in, flat_out, R, L, BL, BR)
        return flat_out.reshape(tuple(reversed(xt.shape)))

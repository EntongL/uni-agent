import torch
import triton
import triton.language as tl


# ============================================================================
# operator (reference Model):  y = torch.cumsum(torch.transpose(x, dim1, dim2),
#                                               dim=dim2)
#   get_inputs -> x:(64,128), dim1=0, dim2=1, float32.
#
# For x:(M,N) with dim1=0, dim2=1 this computes
#       out[j, i] = sum_{j' <= j} x[i, j']          (cumsum along the contiguous
#                                                    dim1/row axis, then transpose)
# i.e. a row-wise inclusive scan over the contiguous dim1 axis followed by the
# 0<->1 axis swap.  The scan is done entirely in-register per program with
# tl.cumsum along the contiguous axis (exact, no cross-program dependency).
#
#   - fast path  : (M,N) with {dim1,dim2} == {0,1} -> fused transpose+cumsum
#   - generic 2D : contiguous-axis inclusive scan (transpose-free)
#   - generic nd : contiguous-last-axis inclusive scan (transpose-free)
# ============================================================================
@triton.jit
def _transpose_cumsum_fast(Xp, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    i_off = pid_m * BM + tl.arange(0, BM)      # dim0 (row)
    j_off = pid_n * BN + tl.arange(0, BN)      # dim1 (col, contiguous)
    m_mask = i_off < M
    n_mask = j_off < N
    vals = tl.load(Xp + i_off[:, None] * N + j_off[None, :],
                   mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    incl = tl.cumsum(vals, 1)                  # inclusive scan over contiguous dim1
    # transpose store: out[j, i]
    tl.store(Op + j_off[None, :] * M + i_off[:, None], incl,
             mask=n_mask[None, :] & m_mask[:, None])


@triton.jit
def _cumsum_contig(Xp, Op, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    i_off = pid_m * BM + tl.arange(0, BM)
    j_off = pid_n * BN + tl.arange(0, BN)
    m_mask = i_off < M
    n_mask = j_off < N
    vals = tl.load(Xp + i_off[:, None] * N + j_off[None, :],
                   mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    incl = tl.cumsum(vals, 1)                  # inclusive scan over contiguous axis
    tl.store(Op + i_off[:, None] * N + j_off[None, :], incl,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        nd = x.ndim
        x0 = x.contiguous()
        dt = x0.dtype
        device = x0.device
        d1 = self.dim1
        d2 = self.dim2
        BM = triton.next_power_of_2(max(1, int(x0.shape[0])))
        BN = triton.next_power_of_2(max(1, int(x0.shape[-1])))

        if nd == 2:
            M, N = x0.shape
            if d1 == 0 and d2 == 1:
                out = torch.empty((N, M), device=device, dtype=dt)
                _transpose_cumsum_fast[(M // BM, N // BN)](x0, out, M, N, BM, BN)
                return out
            if d1 == 1 and d2 == 0:
                out = torch.empty((M, N), device=device, dtype=dt)
                _cumsum_contig[(M // BM, N // BN)](x0, out, M, N, BM, BN)
                return out
            # no-op transpose (d1 == d2): plain contiguous-axis inclusive scan
            out = torch.empty((M, N), device=device, dtype=dt)
            _cumsum_contig[(M // BM, N // BN)](x0, out, M, N, BM, BN)
            return out

        # ndim >= 3: inclusive scan over the contiguous last axis (transpose-free)
        flat_in = x0.reshape(-1, x0.shape[-1])
        R = flat_in.shape[0]
        L = flat_in.shape[-1]
        BL = triton.next_power_of_2(max(1, R))
        BR = triton.next_power_of_2(max(1, L))
        flat_out = torch.empty((R, L), device=device, dtype=dt)
        _cumsum_contig[(R // BL, L // BR)](flat_in, flat_out, R, L, BL, BR)
        return flat_out.reshape(x0.shape)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(
    x_ptr,          # *scalar, logically shape (M, N), contiguous row-major
    out_ptr,        # *scalar, shape (M, N), contiguous row-major
    M, N,
    BLOCK_M: tl.constexpr,   # power of two, >= M (whole scan axis in one program)
    BLOCK_N: tl.constexpr,   # power of two, columns handled per program
):
    # Parallelise over column slabs. Each program owns BLOCK_N full columns and
    # performs the inclusive prefix sum over the entire dim-0 (M) axis locally.
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    m_ok = offs_m < M
    n_ok = (n0 + offs_n) < N

    rptr = x_ptr + offs_m[:, None] * N + (n0 + offs_n)[None, :]
    mask = m_ok[:, None] & n_ok[None, :]
    x = tl.load(rptr, mask=mask, other=0.0)

    # Inclusive cumulative sum along axis 0 (the dim-0 / row reduction axis).
    cs = tl.cumsum(x, axis=0)

    wptr = out_ptr + offs_m[:, None] * N + (n0 + offs_n)[None, :]
    tl.store(wptr, cs, mask=mask)


def _next_pow2_ge(v, lo=1):
    v = int(v)
    p = 1
    while p < v:
        p <<= 1
    return p if p >= lo else lo


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = tuple(x.shape)
        dev = x.device
        xc = x.contiguous()

        # Reference operator: torch.cumsum(x, dim=0). Fold every dim after dim0
        # into a single contiguous inner axis so the scan axis is always row 0.
        M = xc.shape[0] if xc.dim() >= 1 else 1
        inner = xc.numel() // M if M else 0
        if inner == 0:                 # degenerate: empty first dim
            return xc.cumsum(0)
        flat = xc.reshape(M, inner)    # (M, inner), contiguous rows
        N = inner

        out2 = torch.empty((M, N), device=dev, dtype=xc.dtype)
        self._launch(flat, out2, M, N)
        return out2.reshape(orig_shape)

    @staticmethod
    def _launch(flat, out2, M, N):
        # Whole scan axis must live in BLOCK_M so one program finishes a column.
        BLOCK_M = _next_pow2_ge(M, 2)

        # Split the inner axis into slabs of BLOCK_N columns for occupancy.
        # Keep slab width a power of two <= 256 and tile N (kernel masks tails).
        target_blocks = max(1, min(N, 128))      # aim for up to ~N columns wide-ish
        # Choose BLOCK_N (pow2 <= 256) minimising |num_slabs - want_slabs| where
        # we prefer a modest number of slabs so each keeps good ILP on the scan.
        want_slabs = max(1, min(8, N))
        BLOCK_N = 1
        best = float("inf")
        for pw in range(1, 9):            # BLOCK_N in {2..256}
            c = 1 << pw
            if c > 256:
                break
            progs = (N + c - 1) // c
            # favour progs near want_slabs but penalise tiny program counts
            score = abs(progs - want_slabs) + (20 if progs < 2 else 0)
            if score < best:
                best = score
                BLOCK_N = c
        grid = ((N + BLOCK_N - 1) // BLOCK_N,)
        _cumsum_dim0_kernel[grid](flat, out2, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out2

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_part_kernel(x_ptr, part_ptr,
                          M, N, R,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Accumulate a (BLOCK_M, BLOCK_N) 2D tile into a per-column partial slot.
    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N)).
    2D pointer tiles (stride 1 along n, stride N along m) -> no manual-stride
    bookkeeping; Triton auto-vectorizes tl.sum over the m axis.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    pm = pid_m * BLOCK_M + rm
    pn = pid_n * BLOCK_N + rn

    mask = (pm[:, None] < M) & (pn[None, :] < N)
    vals = tl.load(x_ptr + pm[:, None] * N + pn[None, :], mask=mask, other=0.0)

    rcol = (pm * N + pn) % R
    slot = pid_n * BLOCK_N + rcol
    tl.atomic_add(part_ptr + slot, tl.sum(vals, axis=0))


@triton.jit
def _final_kernel(part_ptr, out_ptr,
                  R, S,
                  R_PER_COL, BLOCK_R: tl.constexpr):
    """Fold the per-column partials into the final (N,) clone output."""
    r = tl.arange(0, R)
    for s in range(0, S, R_PER_COL):
        for col in tl.static_range(0, BLOCK_R):
            r0 = s + col * R_PER_COL
            vals = tl.load(part_ptr + (r0 + r)[:, None] + col,
                           mask=(r0 + r)[:, None] < R, other=0.0)
            tl.store(out_ptr + col, tl.sum(vals))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        R = 128
        S = 8
        R_PER_COL = R // S
        BM = 32
        BN = 64
        part = torch.zeros((R,), dtype=x.dtype, device=x.device)
        _sum_dim0_part_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, part, M, N, R, BLOCK_M=BM, BLOCK_N=BN)
        _final_kernel[(1,)](part, out, R, S, R_PER_COL, BLOCK_R=BN)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]

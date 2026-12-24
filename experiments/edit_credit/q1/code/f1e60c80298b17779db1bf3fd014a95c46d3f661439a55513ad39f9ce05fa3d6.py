import torch
import triton
import triton.language as tl


@triton.jit
def _min_broadcast_kernel(x_ptr, out_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr):
    # x / out are contiguous 2-D tensors of shape (M, N).  Each program owns a
    # BLOCK_M x BLOCK_N tile spanning the full N width for BLOCK_M rows.  It
    # computes the per-row minimum over N and broadcasts that minimum back across
    # N, which equals torch.minimum(x, amin(x, dim=1).broadcast_as(x)).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    base = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(base, mask=mask, other=float('inf'))

    row_min = tl.min(tile, axis=1)  # shape (BLOCK_M,)

    out_base = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_base, row_min[:, None], mask=mask)


def _pow2_ge(v):
    p = 1
    while p < v:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = _pow2_ge(N)
        BLOCK_M = _pow2_ge(M)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _min_broadcast_kernel[grid](x, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out

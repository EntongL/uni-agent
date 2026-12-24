import torch
import triton
import triton.language as tl


@triton.jit
def _row_min_broadcast_kernel(x_ptr, out_ptr,
                              M, N,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    row0 = pid_m * BLOCK_M

    m_off = row0 + tl.arange(0, BLOCK_M)
    m_mask = m_off < M

    # Accumulate per-row minimum over the whole row using masked tiles.
    min_val = tl.full((BLOCK_M,), float("inf"), dtype=x_ptr.dtype.element_ty)
    for n0 in tl.range(0, N, BLOCK_N):
        n_off = n0 + tl.arange(0, BLOCK_N)
        n_mask = n_off < N
        mask2d = m_mask[:, None] & n_mask[None, :]
        ptrs = x_ptr + m_off[:, None] * N + n_off[None, :]
        x = tl.load(ptrs, mask=mask2d, other=float("inf"))
        row_min = tl.min(x, axis=1)
        min_val = tl.minimum(min_val, row_min)

    # Broadcast the per-row minimum back to the full (M, N) tile.
    for n0 in tl.range(0, N, BLOCK_N):
        n_off = n0 + tl.arange(0, BLOCK_N)
        n_mask = n_off < N
        mask2d = m_mask[:, None] & n_mask[None, :]
        out_ptrs = out_ptr + m_off[:, None] * N + n_off[None, :]
        broadcasted = min_val[:, None] + tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
        tl.store(out_ptrs, broadcasted, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 128

        grid = (triton.cdiv(M, BLOCK_M),)
        _row_min_broadcast_kernel[grid](x, out, M, N,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out

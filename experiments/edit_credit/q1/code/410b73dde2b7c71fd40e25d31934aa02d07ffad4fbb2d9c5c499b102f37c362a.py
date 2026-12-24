import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_min_kernel(
    x_ptr, indices_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    cols = tl.load(indices_ptr + tl.arange(0, BLOCK_K))
    x_ptrs = x_ptr + rows[:, None] * N + cols[None, :]
    vals = tl.load(x_ptrs, mask=row_mask[:, None], other=float('inf'))
    result = tl.min(vals, axis=1)
    tl.store(out_ptr + rows, result, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim):
        super().__init__()
        self.index_dim = index_dim

    def forward(self, x, indices):
        out = torch.empty((indices.shape[0],), dtype=x.dtype, device=x.device)
        M = x.shape[0]
        N = x.shape[1]
        K = indices.shape[0]
        BLOCK_M = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _index_select_min_kernel[grid](
            x, indices, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_K=K,
        )
        return out

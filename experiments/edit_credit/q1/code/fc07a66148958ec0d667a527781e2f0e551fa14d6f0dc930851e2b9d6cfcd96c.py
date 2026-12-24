import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_any_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    n = tl.program_id(0)
    cols = n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    result = tl.zeros([BLOCK_N], dtype=tl.int32)
    for m_start in range(0, M, BLOCK_M):
        rows = m_start + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
        s = tl.sigmoid(x)
        tile_any = tl.max(tl.where(s != 0, 1, 0), axis=0)
        result = tl.maximum(result, tile_any)
    tl.store(out_ptr + cols, result.to(out_ptr.dtype.element_ty), mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        BLOCK_M = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _sigmoid_any_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out

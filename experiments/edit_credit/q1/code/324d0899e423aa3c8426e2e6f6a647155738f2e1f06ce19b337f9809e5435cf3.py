import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, dim,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    if dim == 0:
        # sum along dim 0 -> output shape (N,)
        cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for m in range(0, M, BLOCK_M):
            rows = m + tl.arange(0, BLOCK_M)
            mask = (rows[:, None] < M) & col_mask[None, :]
            xv = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
            yv = tl.load(y_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
            acc += tl.sum((xv == yv).to(tl.int32), axis=0)
        tl.store(out_ptr + cols, acc, mask=col_mask)
    else:
        # sum along dim 1 -> output shape (M,)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
        for n in range(0, N, BLOCK_N):
            cols = n + tl.arange(0, BLOCK_N)
            mask = row_mask[:, None] & (cols[None, :] < N)
            xv = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
            yv = tl.load(y_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
            acc += tl.sum((xv == yv).to(tl.int32), axis=1)
        tl.store(out_ptr + rows, acc, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        dim = self.input_size
        if dim == 0:
            out = torch.empty((N,), device=x.device, dtype=torch.int32)
            grid = (triton.cdiv(N, 64),)
        else:
            out = torch.empty((M,), device=x.device, dtype=torch.int32)
            grid = (triton.cdiv(M, 64),)
        _eq_sum_kernel[grid](x, y, out, M, N, dim,
                             BLOCK_M=64, BLOCK_N=64)
        return out

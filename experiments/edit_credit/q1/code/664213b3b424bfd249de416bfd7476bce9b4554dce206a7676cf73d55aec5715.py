import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(X, Y, Out, N, M, SUM_DIM, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one output row/col index.
    # Output shape depends on SUM_DIM.
    # For SUM_DIM == 0: output has shape (M,), each program handles one col j.
    # For SUM_DIM == 1: output has shape (N,), each program handles one row i.
    if SUM_DIM == 0:
        j = pid
        acc = tl.zeros((BLOCK_N,), dtype=Out.dtype.element_ty)
        for i0 in range(0, N, BLOCK_N):
            rows = i0 + tl.arange(0, BLOCK_N)
            mask = rows < N
            xv = tl.load(X + rows * M + j, mask=mask, other=0.0)
            yv = tl.load(Y + rows * M + j, mask=mask, other=0.0)
            eq = (xv == yv).to(Out.dtype.element_ty)
            acc += eq
        tl.store(Out + j, tl.sum(acc))
    else:
        i = pid
        acc = tl.zeros((BLOCK_M,), dtype=Out.dtype.element_ty)
        for j0 in range(0, M, BLOCK_M):
            cols = j0 + tl.arange(0, BLOCK_M)
            mask = cols < M
            xv = tl.load(X + i * M + cols, mask=mask, other=0.0)
            yv = tl.load(Y + i * M + cols, mask=mask, other=0.0)
            eq = (xv == yv).to(Out.dtype.element_ty)
            acc += eq
        tl.store(Out + i, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[:-1] if self.input_size == x.dim() - 1 else x.shape[:x.dim() - 1],
                          dtype=torch.float32, device=x.device)
        # Determine output size
        if self.input_size == 0:
            out_size = x.shape[1]
        else:
            out_size = x.shape[0]
        n, m = x.shape[0], x.shape[1]
        grid = (out_size,)
        _eq_sum_kernel[grid](x, y, out, n, m, self.input_size, BLOCK_N=32, BLOCK_M=32)
        return out

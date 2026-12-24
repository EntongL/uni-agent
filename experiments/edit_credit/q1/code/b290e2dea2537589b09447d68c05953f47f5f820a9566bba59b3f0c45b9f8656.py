import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sub_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (the last dimension, length N) and computes
    #   Y[row, i] = (inclusive prefix sum of X[row, :]) - 1
    # The cast to the accumulation dtype is handled by the output tensor's dtype.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    cs = tl.cumsum(x, axis=0)
    cs = cs - 1
    tl.store(Y + row * N + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype):
        super().__init__()
        self.dim = dim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.shape[-1]
        if x.dim() > 1:
            row_shape = x.shape[:-1]
            total_rows = int(torch.tensor(row_shape).prod().item())
            x2d = x.view(total_rows, N)
        else:
            total_rows = 1
            x2d = x.view(1, N)

        y = torch.empty_like(x2d, dtype=self.dtype)

        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_sub_kernel[(total_rows,)](x2d, y, N, BLOCK_SIZE=BLOCK_SIZE)

        return y.view(x.shape)

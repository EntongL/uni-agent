import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, N, dim, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    # x, y are [M, N]; dim is the reduction dimension index.
    # For this operator dim == N (i.e. reduce along the last axis).
    # Compute offset base for this row.
    # Layout: x[row, col] at x_ptr + row * N + col
    col = tl.arange(0, BLOCK_N)
    mask = col < N
    xv = tl.load(x_ptr + row * N + col, mask=mask, other=0.0)
    yv = tl.load(y_ptr + row * N + col, mask=mask, other=0.0)
    eq = (xv == yv).to(tl.float32)
    result = tl.sum(eq, axis=0)
    # Output is 1-D of length M (reduced along last dim)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(M, dtype=torch.float32, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _eq_sum_kernel[(M,)](x, y, out, N, self.input_size, BLOCK_N=BLOCK_N)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    row = tl.arange(0, BLOCK_M)
    mask = row < M
    xv = tl.load(x_ptr + row * N + col, mask=mask, other=0.0)
    yv = tl.load(y_ptr + row * N + col, mask=mask, other=0.0)
    eq = (xv == yv).to(tl.float32)
    result = tl.sum(eq, axis=0)
    tl.store(out_ptr + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(N, dtype=torch.float32, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        _eq_sum_kernel[(N,)](x, y, out, M, N, BLOCK_M=BLOCK_M)
        return out

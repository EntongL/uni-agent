import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    x = tl.load(x_ptr + offs_m * N + col, mask=mask_m, other=0.0)
    y = tl.load(y_ptr + offs_m * N + col, mask=mask_m, other=0.0)
    result = tl.sum(tl.where(x == y, 1.0, 0.0))
    tl.store(out_ptr + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(N, device=x.device, dtype=torch.float32)
        BLOCK_M = max(16, triton.next_power_of_2(M))
        _eq_sum_kernel[(N,)](x, y, out, M, N, BLOCK_M=BLOCK_M)
        return out

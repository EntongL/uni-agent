import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, input_size, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    if input_size == 1:
        # sum along dim 1 -> output shape (M,)
        row = tl.program_id(0)
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        x = tl.load(x_ptr + row * N + offs_n, mask=mask_n, other=0.0)
        y = tl.load(y_ptr + row * N + offs_n, mask=mask_n, other=0.0)
        result = tl.sum(tl.where(x == y, 1.0, 0.0))
        tl.store(out_ptr + row, result)
    else:
        # sum along dim 0 -> output shape (N,)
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
        if self.input_size == 1:
            out = torch.empty(M, device=x.device, dtype=torch.float32)
            grid = (M,)
        else:
            out = torch.empty(N, device=x.device, dtype=torch.float32)
            grid = (N,)
        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _eq_sum_kernel[grid](x, y, out, M, N, self.input_size, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out

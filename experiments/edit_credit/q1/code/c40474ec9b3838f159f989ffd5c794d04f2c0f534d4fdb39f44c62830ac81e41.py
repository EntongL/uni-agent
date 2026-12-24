import torch
import triton
import triton.language as tl


@triton.jit
def _eq_sum_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    # Each program handles a contiguous chunk of columns [col0, col0 + BLOCK_M)
    # and accumulates, over all rows, the count of positions where x == y.
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < N

    acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for r in range(0, M):
        x = tl.load(x_ptr + r * N + offs_m, mask=mask_m, other=0.0)
        y = tl.load(y_ptr + r * N + offs_m, mask=mask_m, other=0.0)
        eq = (x == y).to(tl.int32)
        acc += eq

    tl.store(out_ptr + offs_m, acc, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Reference: torch.sum(torch.eq(x, y), dim=self.input_size)
        # x, y are 2D (M, N). Summing along dim 0 gives shape (N,).
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape

        out = torch.empty((N,), dtype=torch.int64, device=x.device)

        BLOCK_M = 128
        grid = (triton.cdiv(N, BLOCK_M),)
        _eq_sum_kernel[grid](x, y, out, M, N, BLOCK_M=BLOCK_M)
        return out

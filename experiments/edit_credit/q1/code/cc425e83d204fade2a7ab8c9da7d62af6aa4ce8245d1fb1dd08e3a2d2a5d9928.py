import torch
import triton
import triton.language as tl


@triton.jit
def _gt_triu_kernel(x_ptr, out_ptr, M, N, diagonal, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # triu with diagonal: keep element if col - row >= diagonal
    keep = (offs_n[None, :] - offs_m[:, None]) >= diagonal
    result = tl.where(keep & mask, (x > 0).to(out_ptr.dtype.element_ty), 0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gt_triu_kernel[grid](
            x, out, M, N, self.kernel_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out

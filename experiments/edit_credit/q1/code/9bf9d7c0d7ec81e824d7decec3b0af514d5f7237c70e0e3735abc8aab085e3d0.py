import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(X_ptr, Y_ptr, M, N, diagonal, min_val,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    base = offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(X_ptr + base, mask=mask2d, other=0.0)
    # torch.tril(x, diagonal=d): keep element (i, j) where j <= i + d
    tril_mask = (offs_n[None, :] <= (offs_m[:, None] + diagonal))
    x = tl.where(tril_mask & mask2d, x, 0.0)
    # clamp_min applied to whole tensor (incl. zeroed upper triangle)
    x = tl.maximum(x, min_val)
    tl.store(Y_ptr + base, x, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        y = torch.empty_like(x)
        BLOCK_M: tl.constexpr = 16
        BLOCK_N: tl.constexpr = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_clamp_min_kernel[grid](x, y, M, N, self.diagonal, self.min_val,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y

import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_fused(
    X_ptr, OUT_ptr,
    M, N,
    diagonal, min_val,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # tril: keep element (i,j) where j <= i + diagonal, else 0
    tril_keep = offs_n[None, :] <= (offs_m[:, None] + diagonal)
    x = tl.where(tril_keep & mask_2d, x, 0.0)

    # clamp_min
    x = tl.maximum(x, min_val)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, x, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape[0], x.shape[1]
        out = torch.empty(M, N, device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_clamp_min_fused[grid](x, out, M, N, self.diagonal, self.min_val, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    X_ptr, OUT_ptr,
    M, N,
    diagonal, min_val,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # tril condition: keep element (i, j) if j <= i + diagonal  => i - j >= -diagonal
    # i.e., offs_m - offs_n >= -diagonal  =>  offs_n - offs_m <= diagonal
    tril_mask = (offs_n[None, :] - offs_m[:, None]) <= diagonal

    valid = mask_2d & tril_mask

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=0.0)
    # where tril mask is false, output 0; then clamp_min
    x = tl.where(tril_mask, x, 0.0)
    x = tl.maximum(x, min_val)
    x = tl.where(mask_2d, x, 0.0)

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], x, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_clamp_min_kernel[grid](
            x, out,
            M, N,
            self.diagonal, self.min_val,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out

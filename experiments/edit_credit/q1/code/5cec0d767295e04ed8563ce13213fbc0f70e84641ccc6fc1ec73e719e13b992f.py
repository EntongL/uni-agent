import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    x_ptr, out_ptr,
    BATCH, M, N,
    diagonal, min_val,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    # tril: keep where col <= row + diagonal  =>  n <= m + diagonal
    tril_mask = (offs_n[None, :] <= offs_m[:, None] + diagonal)
    keep = mask2d & tril_mask
    base = pid_b.to(tl.int64) * (M * N)
    ptrs = x_ptr + base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
    vals = tl.load(ptrs, mask=mask2d, other=0.0)
    vals = tl.where(keep, vals, 0.0)
    vals = tl.maximum(vals, min_val)
    tl.store(out_ptr + base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64), vals, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        diagonal = self.diagonal
        min_val = self.min_val
        M, N = x.shape[-2], x.shape[-1]
        BATCH = x.numel() // (M * N)
        # fixed power-of-2 block sizes; grid tiles the M,N dims
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (BATCH, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_clamp_min_kernel[grid](
            x, out, BATCH, M, N, diagonal, min_val,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out

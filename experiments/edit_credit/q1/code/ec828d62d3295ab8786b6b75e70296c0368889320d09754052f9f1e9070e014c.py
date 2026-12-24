import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_2d_kernel(
    x_ptr, out_ptr,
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
    mask2d = mask_m[:, None] & mask_n[None, :]
    # tril: keep where col <= row + diagonal  =>  n <= m + diagonal
    tril_mask = (offs_n[None, :] <= offs_m[:, None] + diagonal)
    keep = mask2d & tril_mask
    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    vals = tl.where(keep, vals, 0.0)
    vals = tl.maximum(vals, min_val)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], vals, mask=mask2d)


@triton.jit
def _tril_clamp_min_batched_kernel(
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
    tril_mask = (offs_n[None, :] <= offs_m[:, None] + diagonal)
    keep = mask2d & tril_mask
    base = pid_b * M * N
    ptrs = x_ptr + base + offs_m[:, None] * N + offs_n[None, :]
    vals = tl.load(ptrs, mask=mask2d, other=0.0)
    vals = tl.where(keep, vals, 0.0)
    vals = tl.maximum(vals, min_val)
    tl.store(out_ptr + base + offs_m[:, None] * N + offs_n[None, :], vals, mask=mask2d)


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
        if x.dim() == 2:
            M, N = x.shape
            BLOCK_M = triton.next_power_of_2(max(1, M))
            BLOCK_N = triton.next_power_of_2(max(1, N))
            # cap block sizes
            BLOCK_M = min(BLOCK_M, 1024)
            BLOCK_N = min(BLOCK_N, 1024)
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _tril_clamp_min_2d_kernel[grid](
                x, out, M, N, diagonal, min_val,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
        else:
            # batched: leading dims collapsed into BATCH, last two are M, N
            M, N = x.shape[-2], x.shape[-1]
            BATCH = x.numel() // (M * N)
            BLOCK_M = triton.next_power_of_2(max(1, M))
            BLOCK_N = triton.next_power_of_2(max(1, N))
            BLOCK_M = min(BLOCK_M, 1024)
            BLOCK_N = min(BLOCK_N, 1024)
            grid = (BATCH, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _tril_clamp_min_batched_kernel[grid](
                x, out, BATCH, M, N, diagonal, min_val,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
        return out

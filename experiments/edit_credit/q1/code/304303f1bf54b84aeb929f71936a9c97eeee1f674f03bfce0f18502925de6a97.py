import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    X_ptr, OUT_ptr,
    M, N,
    diagonal, min_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 2D offsets for the tile
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Compute addresses: row-major, X is (M, N)
    # For a batched tensor, we handle 2D only here; for higher-dim we flatten
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]

    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # tril mask: keep element (i, j) if j <= i + diagonal
    tril_mask = (offs_n[None, :] <= offs_m[:, None] + diagonal) & mask_2d
    x = tl.where(tril_mask, x, 0.0)

    # clamp_min
    x = tl.maximum(x, min_val)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, x, mask=mask_2d)


@triton.jit
def _tril_clamp_min_batched_kernel(
    X_ptr, OUT_ptr,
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
    mask_2d = mask_m[:, None] & mask_n[None, :]

    base = pid_b * M * N
    x_ptrs = X_ptr + base + offs_m[:, None] * N + offs_n[None, :]

    x = tl.load(x_ptrs, mask=mask_2d, other=0.0)

    # tril mask: keep element (i, j) if j <= i + diagonal
    tril_mask = (offs_n[None, :] <= offs_m[:, None] + diagonal) & mask_2d
    x = tl.where(tril_mask, x, 0.0)

    # clamp_min
    x = tl.maximum(x, min_val)

    out_ptrs = OUT_ptr + base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, x, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_orig_shape = x.shape
        if x.dim() == 2:
            M, N = x.shape
            x_2d = x
            out = torch.empty_like(x_2d)
            BLOCK_SIZE = 16
            grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
            _tril_clamp_min_kernel[grid](
                x_2d, out, M, N,
                self.diagonal, self.min_val,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return out
        else:
            # Handle batched case: reshape to (B, M, N) where last two dims are the matrix dims
            # For tril, the last two dimensions are the row/col dims
            B = x.numel() // (x.shape[-2] * x.shape[-1])
            M, N = x.shape[-2], x.shape[-1]
            x_3d = x.reshape(B, M, N)
            out_3d = torch.empty_like(x_3d)
            BLOCK_M = 16
            BLOCK_N = 16
            grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _tril_clamp_min_batched_kernel[grid](
                x_3d, out_3d, B, M, N,
                self.diagonal, self.min_val,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out_3d.reshape(x_orig_shape)

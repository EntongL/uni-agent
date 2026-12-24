import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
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
        x_shape = x.shape
        if x.dim() == 2:
            M, N = x.shape
            BATCH = 1
            x_3d = x.unsqueeze(0)  # (1, M, N)
            out_3d = torch.empty_like(x_3d)
            BLOCK_M = 16
            BLOCK_N = 16
            grid = (BATCH, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _tril_clamp_min_kernel[grid](
                x_3d, out_3d, BATCH, M, N,
                self.diagonal, self.min_val,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out_3d.squeeze(0)
        else:
            # For higher-dim, flatten all leading dims into batch
            M, N = x.shape[-2], x.shape[-1]
            BATCH = x.numel() // (M * N)
            x_3d = x.reshape(BATCH, M, N)
            out_3d = torch.empty_like(x_3d)
            BLOCK_M = 16
            BLOCK_N = 16
            grid = (BATCH, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _tril_clamp_min_kernel[grid](
                x_3d, out_3d, BATCH, M, N,
                self.diagonal, self.min_val,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out_3d.reshape(x_shape)

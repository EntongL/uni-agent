import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(x_ptr, out_ptr,
                      H, W,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)

    base = pid_bc * H * W
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = x_ptr + base + offs_m[:, None] * W + offs_n[None, :]
    x = tl.load(x_ptrs)

    x = tl.maximum(x, 0.0)

    # torch.tril keeps the lower triangle of the last two dims:
    # element (row=h, col=w) is kept when col >= row, i.e. w >= h.
    mask = (offs_n[None, :] >= offs_m[:, None]) & \
           (offs_m[:, None] < H) & (offs_n[None, :] < W)

    x = tl.where(mask, x, 0.0)

    out_ptrs = x_ptrs
    tl.store(out_ptrs, x)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        ndim = x.dim()
        out = torch.empty_like(x)

        if ndim == 2:
            B, C = 1, 1
            H, W = orig_shape[0], orig_shape[1]
        elif ndim == 4:
            B, C, H, W = orig_shape
        else:
            B, C = 1, 1
            H, W = orig_shape[-2], orig_shape[-1]

        BM = 64
        BN = 64
        grid = (triton.cdiv(H, BM), triton.cdiv(W, BN), B * C)
        _relu_tril_kernel[grid](x, out, H, W,
                                BLOCK_M=BM, BLOCK_N=BN)
        return out

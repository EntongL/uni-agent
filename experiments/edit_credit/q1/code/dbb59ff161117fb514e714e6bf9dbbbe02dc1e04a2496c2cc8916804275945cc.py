import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(x_ptr, out_ptr, B, C, H, W, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    base = pid_bc * H * W
    offs = base + offs_m[:, None] * W + offs_n[None, :]

    mask = (offs_m[:, None] < H) & (offs_n[None, :] < W)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # lower-triangular over last two dims (i >= j), then ReLU
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    x = tl.where(tril_mask, x, 0.0)
    x = tl.maximum(x, 0.0)

    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(H, BLOCK_M), triton.cdiv(W, BLOCK_N), B * C)
        _relu_tril_kernel[grid](x, out, B, C, H, W, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out

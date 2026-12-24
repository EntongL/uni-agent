import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Y, B, W, H, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < W
    mask_n = offs_n < H
    mask2d = mask_m[:, None] & mask_n[None, :]

    # row stride for last two dims
    base = X + b * W * H
    ptrs = base + offs_m[:, None] * H + offs_n[None, :]

    x = tl.load(ptrs, mask=mask2d, other=0.0)
    a = tl.acos(x)

    # triu: keep where column index >= row index
    triu_mask = offs_n[None, :] >= offs_m[:, None]
    out = tl.where(triu_mask, a, 0.0)

    y_ptrs = Y + b * W * H + offs_m[:, None] * H + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, W, H = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(W, BLOCK_SIZE), triton.cdiv(H, BLOCK_SIZE), B)
        _acos_triu_kernel[grid](x, y, B, W, H, BLOCK_SIZE=BLOCK_SIZE)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel(X, Y, OUT, total_x, hw_count, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_x
    # x shape (1, C, H, W) with H*W = hw_count, y shape (1,1,H,W)
    # y index for x linear index i is i % hw_count
    x_val = tl.load(X + offs, mask=mask)
    y_idx = offs % hw_count
    y_val = tl.load(Y + y_idx, mask=mask)
    prod = x_val * y_val
    # deg2rad: multiply by pi/180
    DEG2RAD = 0.017453292519943295
    res = prod * DEG2RAD
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        shape = x.shape
        # assume (N, C, H, W), y (N, 1, H, W) broadcast over C
        # flatten: total_x = x.numel(), hw_count = H*W = shape[-1]*shape[-2]
        hw_count = shape[-1] * shape[-2]
        total_x = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_x, BLOCK_SIZE),)
        _mul_deg2rad_kernel[grid](x, y, out, total_x, hw_count, BLOCK_SIZE=BLOCK_SIZE)
        return out

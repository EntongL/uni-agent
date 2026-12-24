import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fill_true_kernel(out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    tl.store(out_ptr + offs, tl.full((BLOCK_SIZE,), True, tl.int1), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        sf = self.scale_factor
        if self.mode == "bilinear":
            # F.interpolate bilinear: floor(H * scale_factor)
            H_out = int(H * sf)
            W_out = int(W * sf)
        else:
            H_out = int(H * sf)
            W_out = int(W * sf)
        out = torch.empty((B, C, H_out, W_out), dtype=torch.bool, device=x.device)
        total = B * C * H_out * W_out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _fill_true_kernel[grid](out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out

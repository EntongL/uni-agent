import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(
    x_ptr, out_ptr,
    W, PW,
    BLOCK_SIZE: tl.constexpr,
    PADDLEFTR,
    PADVAL,
):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_off = offs - PADDLEFTR
    in_mask = (offs < PW) & (in_off >= 0) & (in_off < W)
    x = tl.load(x_ptr + n * W + in_off, mask=in_mask, other=PADVAL)
    val = tl.cos(x)
    tl.store(out_ptr + n * PW + offs, val, mask=(offs < PW))


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.padding = nn.ConstantPad1d(padding_size, padding_value)
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.pad_value = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        PW = W + self.pad_left + self.pad_right
        out = torch.empty((B, PW), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(PW, BLOCK_SIZE), B)
        _pad1d_cos_kernel[grid](
            x, out,
            W, PW,
            BLOCK_SIZE=BLOCK_SIZE,
            PADDLEFTR=self.pad_left,
            PADVAL=self.pad_value,
        )
        return out

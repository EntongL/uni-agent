import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT,
                      pad_left, pad_right, pad_val,
                      W, OUT_W,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_SIZE
    cols = c0 + tl.arange(0, BLOCK_SIZE)
    mask = cols < OUT_W
    xcol = cols - pad_left
    valid = mask & (xcol >= 0) & (xcol < W)
    xptr = X + row * W + xcol
    val = tl.load(xptr, mask=valid, other=pad_val)
    val = tl.where(valid, val, pad_val)
    res = tl.cos(val)
    optr = OUT + row * OUT_W + cols
    tl.store(optr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        pad_left, pad_right = padding_size
        self.pad_left = int(pad_left)
        self.pad_right = int(pad_right)
        self.pad_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2:
            B, W = x.shape
        else:
            B = 1
            W = x.numel()
        out_w = W + self.pad_left + self.pad_right
        out = torch.empty((B, out_w), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (B, triton.cdiv(out_w, BLOCK_SIZE))
        _pad1d_cos_kernel[grid](
            x, out,
            self.pad_left, self.pad_right, self.pad_value,
            W, out_w,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

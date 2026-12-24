import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(
    X_ptr,          # *fp32, shape (B, W), row-major
    OUT_ptr,        # *fp32, shape (B, W + padL + padR), row-major
    B,
    W,              # inner size of input
    OUTW,           # inner size of output = W + padL + padR
    padL,
    padR,
    PADV,
):
    pid_b = tl.program_id(0)
    j = tl.program_id(1)

    # input index into the original (unpadded) row
    src = j - padL
    # element is inside the original data region when padL <= j < padL + W
    in_range = (src >= 0) & (src < W)

    val = tl.where(in_range, tl.load(X_ptr + pid_b * W + src), PADV)
    out = tl.cos(val)
    tl.store(OUT_ptr + pid_b * OUTW + j, out)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        # ConstantPad1d pads the innermost (last) dimension.
        # For a (B, W) tensor: padL = padding_size[0], padR = padding_size[1].
        if isinstance(padding_size, (list, tuple)):
            padL = int(padding_size[0])
            padR = int(padding_size[1])
        else:
            padL = int(padding_size)
            padR = int(padding_size)
        self.padL = padL
        self.padR = padR
        self.pad_value = float(padding_value)

    def forward(self, x):
        dev = x.device
        dtype = x.dtype
        x2 = x.contiguous()
        B, W = x2.shape
        OUTW = W + self.padL + self.padR
        out = torch.empty((B, OUTW), device=dev, dtype=dtype)
        grid = (B, OUTW)
        _pad1d_cos_kernel[grid](
            x2, out, B, W, OUTW, self.padL, self.padR, self.pad_value
        )
        return out

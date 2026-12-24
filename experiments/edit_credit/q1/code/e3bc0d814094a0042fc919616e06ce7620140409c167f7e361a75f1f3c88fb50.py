import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_kernel(
    X,           # *fp32 input (B, C, H, W) contiguous
    Y,           # *fp32 output (B, C, H+2, W+2) contiguous
    pad_val,     # fp32 scalar padding value
    B, C, H, W,  # input spatial dims
    Ho, Wo,      # output spatial dims = H+2, W+2
    CWH,         # C * W * H  (stride factor between b in input)
    CH,          # C * H      (stride factor between c in input)
    CW,          # W          (stride factor between h in input)  == W
    total,       # total output elements
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # Decompose flat output index -> (b, c, oh, ow)
    # layout: ((b, c), oh, ow) row-major over (B, C, Ho, Wo)
    ow = offs % Wo
    t1 = offs // Wo
    oh = t1 % Ho
    t2 = t1 // Ho
    c = t2 % C
    b = t2 // C

    # Interior test: 1 <= oh <= H and 1 <= ow <= W  (pad width = 1 each side)
    interior = (oh >= 1) & (oh <= H) & (ow >= 1) & (ow <= W)

    # input flat index for interior element x[b, c, oh-1, ow-1]
    ih = oh - 1
    iw = ow - 1
    in_idx = ((b * C + c) * H + ih) * W + iw

    safe_in_idx = tl.where(interior, in_idx, 0)
    x_val = tl.load(X + safe_in_idx, mask=mask & interior, other=0.0)
    exp_val = tl.exp(x_val)

    out_val = tl.where(interior, exp_val, pad_val.to(tl.float32))
    out_val = tl.where(mask, out_val, 0.0)

    tl.store(Y + offs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        Ho = H + 2
        Wo = W + 2
        total = B * C * Ho * Wo

        y = torch.empty((B, C, Ho, Wo), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _exp_pad_kernel[grid](
            x, y,
            self.padding_value,
            B, C, H, W,
            Ho, Wo,
            C * W * H,
            C * H,
            W,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y

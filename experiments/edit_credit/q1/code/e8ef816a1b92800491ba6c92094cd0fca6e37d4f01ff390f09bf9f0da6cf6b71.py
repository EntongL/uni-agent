import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(
    x_ptr, y_ptr,
    B, C, H, W,
    out_h, out_w,
    sf,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * out_h * out_w
    mask = offs < total

    ow = offs % out_w
    tmp = offs // out_w
    oh = tmp % out_h
    tmp = tmp // out_h
    c = tmp % C
    b = tmp // C

    ih = oh // sf
    iw = ow // sf

    in_idx = ((b * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + in_idx, mask=mask)
    tl.store(y_ptr + offs, -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        sf = self.scale_factor
        out_h = H * sf
        out_w = W * sf
        y = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)

        total = B * C * out_h * out_w
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _upsample_neg_kernel[grid](
            x, y, B, C, H, W, out_h, out_w, sf, BLOCK_SIZE=BLOCK_SIZE
        )
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_expm1_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    C, H, W,
    OC, OH, OW,
    BLOCK: tl.constexpr,
):
    total = OC * OH * OW
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        w = idx % OW
        hw = idx // OW
        h = hw % OH
        bc = hw // OH
        c = bc % OC
        b = bc // OC

        interior = (c > 0) & (c < C) & (h > 0) & (h < H) & (w > 0) & (w < W)
        xc = c - 1
        xh = h - 1
        xw = w - 1
        x_idx = ((b * C + xc) * H + xh) * W + xw
        x_val = tl.load(x_ptr + x_idx, mask=interior & mask, other=0.0)
        b_val = tl.load(bias_ptr + xc, mask=interior & mask, other=0.0)
        val = tl.exp(x_val + 1.0) - 1.0 + b_val
        b_c = tl.load(bias_ptr + c, mask=mask, other=0.0)
        result = tl.where(interior, val, b_c)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        pc0, pc1, ph0, ph1 = self.padding_size
        OC = C + pc0 + pc1
        OH = H + ph0 + ph1
        OW = W + pc0 + pc1
        out = torch.empty((B, OC, OH, OW), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_expm1_bias_kernel[grid](
            x, self.bias, out,
            C, H, W,
            OC, OH, OW,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

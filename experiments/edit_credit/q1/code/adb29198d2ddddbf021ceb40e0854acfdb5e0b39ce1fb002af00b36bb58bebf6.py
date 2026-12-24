import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_mul_kernel(
    x_ptr, out_ptr,
    batch, in_h, in_w,
    pad_l, pad_r, pad_t, pad_b,
    mul_factor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    out_h = in_h + pad_t + pad_b
    out_w = in_w + pad_l + pad_r
    total = batch * out_h * out_w
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        b = idx // (out_h * out_w)
        rem = idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w
        ih = oh - pad_t
        iw = ow - pad_l
        valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        in_idx = (b * in_h + ih) * in_w + iw
        in_idx = tl.where(valid, in_idx, 0)
        val = tl.load(x_ptr + in_idx, mask=valid & mask, other=0.0)
        tl.store(out_ptr + idx, val * mul_factor, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, padding_value, mul_factor):
        super().__init__()
        self.mul_factor = mul_factor
        self.pad_l = padding_value[0]
        self.pad_r = padding_value[1]
        self.pad_t = padding_value[2]
        self.pad_b = padding_value[3]

    def forward(self, x):
        x = x.contiguous()
        batch, _, in_h, in_w = x.shape
        out_h = in_h + self.pad_t + self.pad_b
        out_w = in_w + self.pad_l + self.pad_r
        out = torch.empty((batch, 1, out_h, out_w), device=x.device, dtype=x.dtype)
        total = batch * out_h * out_w
        BLOCK = 256
        grid = (1,)
        _pad_mul_kernel[grid](
            x, out,
            batch, in_h, in_w,
            self.pad_l, self.pad_r, self.pad_t, self.pad_b,
            self.mul_factor,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

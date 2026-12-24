import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    C, H, W,
    pad_h, pad_w,
    value,
    OUT_H, OUT_W,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    for group in range(pid, C * H, nprogs):
        c = group % C
        b = group // C

        x_base = (b * C + c) * H * W
        out_base = (b * C + c) * OUT_H * OUT_W

        # addcmul(self.weight, self.weight) broadcasts weight[b, c] over the
        # spatial dims, so result = (1 + weight[b, c]) * padded[b, c, h, w].
        wval = tl.load(w_ptr + b * C + c).to(tl.float32)

        for start in range(0, n_cols, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols

            h = offs // OUT_W
            w = offs % OUT_W

            hi = h - pad_h
            wi = w - pad_w

            in_mask = mask & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)

            # padded value: x inside the original region, `value` on the border.
            xi = tl.load(x_ptr + x_base + hi * W + wi, mask=in_mask, other=0.0)
            xv = tl.where(in_mask, xi, value)

            # addcmul(padded, weight, padded) = padded + weight * padded
            # = (1 + weight) * padded, computed in fp32 to match the reference.
            res = (1.0 + wval) * xv.to(tl.float32)
            res = res.to(out_ptr.dtype.element_ty)

            tl.store(out_ptr + out_base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        # Kept for parity with the reference; forward uses the weight tensor
        # forwarded through the call (see below).
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x, weight=None):
        if weight is None:
            weight = self.weight

        b, c, h, w = x.shape
        pad_h = self.pad_height
        pad_w = self.pad_width
        out_h = h + 2 * pad_h
        out_w = w + 2 * pad_w

        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=torch.float32)

        n_cols = out_h * out_w
        BLOCK_SIZE = 256
        grid = (256,)

        _pad_addcmul_kernel[grid](
            x, weight, out,
            c, h, w,
            pad_h, pad_w,
            self.value,
            out_h, out_w,
            n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

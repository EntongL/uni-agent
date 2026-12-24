import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(
    x_ptr, out_ptr,
    C, H, W, kH, kW,
    stride_in_n, stride_in_c, stride_in_h, stride_in_w,
    BLOCK: tl.constexpr,
):
    # One program per (batch, channel) row of the input tensor.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    total = H * W
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        h = offs // W
        w = offs % W
        x = tl.load(x_ptr + n * stride_in_n + c * stride_in_c
                    + h * stride_in_h + w * stride_in_w, mask=mask)
        val = tl.cos(x)

        # Write into every output position (i,j) where the kxk window
        # covers (h, w): 0 <= h - i < kH and 0 <= w - j < kW.
        for i in range(0, kH):
            for j in range(0, kW):
                cond = (h >= i) & (h - i < kH) & (w >= j) & (w - j < kW)
                m = mask & cond
                out_idx = n * (C * kH * kW * (H - kH + 1) * (W - kW + 1)) \
                    + c * (kH * kW * (H - kH + 1) * (W - kW + 1)) \
                    + (i * (W - kW + 1) + j) * (kH * kW) \
                    + ((h - i) * kW + (w - j))
                tl.store(out_ptr + out_idx, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        if isinstance(feature_dim, (list, tuple)):
            self.kH, self.kW = int(feature_dim[0]), int(feature_dim[1])
        else:
            self.kH = self.kW = int(feature_dim)

    def forward(self, x):
        n, c, H, W = x.shape
        kH, kW = self.kH, self.kW
        out = torch.empty(
            (n, c * kH * kW, (H - kH + 1) * (W - kW + 1)),
            device=x.device, dtype=x.dtype,
        )
        grid = (n * c,)
        _cos_unfold_kernel[grid](
            x, out,
            c, H, W, kH, kW,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            BLOCK=64,
        )
        return out

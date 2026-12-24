import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(
    x_ptr,
    out_ptr,
    N,
    H,
    W,
    kH,
    kW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * H * W
    mask = offs < total

    n = offs // (H * W)
    hw = offs % (H * W)
    h = hw // W
    w = hw % W

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    c = tl.cos(x)

    for kh in range(0, kH):
        for kw in range(0, kW):
            hh = h + kh
            ww = w + kw
            ok = (hh < H) & (ww < W) & mask
            idx = (n * kH * kW + kh * kW + kw) * (H * W) + hh * W + ww
            tl.store(out_ptr + idx, c, mask=ok)


class ModelNew(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        if isinstance(feature_dim, (list, tuple)):
            self.kH = int(feature_dim[0])
            self.kW = int(feature_dim[1])
        else:
            self.kH = int(feature_dim)
            self.kW = int(feature_dim)

    def forward(self, x):
        N, C, H, W = x.shape
        kH = self.kH
        kW = self.kW
        out = torch.empty((N, C * kH * kW, H * W), device=x.device, dtype=x.dtype)
        total = N * H * W
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _cos_unfold_kernel[grid](
            x,
            out,
            N,
            H,
            W,
            kH,
            kW,
            BLOCK=BLOCK,
        )
        return out

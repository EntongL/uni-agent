import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_nkernel(
    X, Y, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # one program per N (batch) slice; loop over its flattened output tiles
    n = tl.program_id(0)
    Ho = H // 2
    Wo = W // 2
    out_per_n = C * Ho * Wo
    Xn = X + n * (C * H * W)
    Yn = Y + n * (C * Ho * Wo)
    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, out_per_n, BLOCK_SIZE):
        o = start + offs
        mask = o < out_per_n
        ow = o % Wo
        c_oh = o // Wo
        oh = c_oh % Ho
        c = c_oh // Ho
        base = (c * H + 2 * oh) * W + 2 * ow
        a00 = tl.load(Xn + base + 0, mask=mask)
        a01 = tl.load(Xn + base + 1, mask=mask)
        a10 = tl.load(Xn + base + W, mask=mask)
        a11 = tl.load(Xn + base + W + 1, mask=mask)
        r = (tl.maximum(a00, 0.0) + tl.maximum(a01, 0.0)
             + tl.maximum(a10, 0.0) + tl.maximum(a11, 0.0)) / 4.0
        tl.store(Yn + o, r, mask=mask)


def _relu_avgpool2d(x):
    x = x.contiguous()
    N, C, H, W = x.shape
    out = torch.empty((N, C, H // 2, W // 2), device=x.device, dtype=x.dtype)
    _relu_avgpool2d_nkernel[(N,)](x, out, C, H, W, BLOCK_SIZE=128)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _relu_avgpool2d(x)

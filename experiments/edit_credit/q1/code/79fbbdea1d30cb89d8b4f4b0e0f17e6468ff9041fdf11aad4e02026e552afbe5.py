import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(X, OUT,
                          B, C, H, W, OH, OW,
                          BLOCK_SIZE: tl.constexpr):
    pid_n = tl.program_id(0)   # n = b * C + c
    pid_m = tl.program_id(1)   # block of output rows

    b = pid_n // C
    c = pid_n % C

    base = (b * C + c).to(tl.int64) * (H * W)

    om = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    om = om.to(tl.float32)
    valid_m = (om < OW) & (om >= 0)

    src_m = (om - 0.5)
    im0 = src_m.to(tl.int32)
    frac_m = src_m - im0.to(tl.float32)
    im1 = im0 + 1
    im0c = tl.minimum(tl.maximum(im0, 0), H - 1)
    im1c = tl.minimum(tl.maximum(im1, 0), H - 1)

    n = base + im0c * W
    m = n + W

    x00 = tl.load(X + n, mask=valid_m, other=0.0)
    x10 = tl.load(X + m, mask=valid_m, other=0.0)
    x01 = tl.load(X + n + 1, mask=valid_m, other=0.0)
    x11 = tl.load(X + m + 1, mask=valid_m, other=0.0)

    a = x00 * 0.5 + x01 * 0.5
    bb = x10 * 0.5 + x11 * 0.5
    v = a * 0.5 + bb * 0.5

    # tanh-approximation GELU, matches torch F.gelu default
    k = 0.7978845608028654
    inner = k * (v + 0.044715 * (v * v * v))
    e = tl.exp(-2.0 * inner)
    t = (1.0 - e) / (1.0 + e)
    y = 0.5 * v * (1.0 + t)

    ob = (b * C + c).to(tl.int64) * (OH * OW)
    omi = om.to(tl.int32)
    tl.store(OUT + ob + omi, y, mask=valid_m)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        OH = int(round(H * self.scale_factor))
        OW = int(round(W * self.scale_factor))
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (B * C, triton.cdiv(OW, BLOCK_SIZE))
        _bilinear_gelu_kernel[grid](
            x, out, B, C, H, W, OH, OW, BLOCK_SIZE=BLOCK_SIZE)
        return out

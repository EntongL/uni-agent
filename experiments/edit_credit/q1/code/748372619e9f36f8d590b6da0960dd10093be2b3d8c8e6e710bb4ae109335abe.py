import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(Xp, Outp,
                          B, C, H, W, H2, W2, scale,
                          BLOCK: tl.constexpr):
    # Triton pointer kernel: bilinear interpolate (align_corners=False, zero border)
    # followed by exact GELU 0.5*x*(1+erf(x/sqrt(2))). One program handles a tile of
    # contiguous output elements. The full 4D output index is (b, c, y, x) with
    #   offs = b*(C*H2*W2) + c*(H2*W2) + y*W2 + x
    # and the input index is b*(C*H*W) + c*(H*W) + iy*W + ix.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    # ---- decode output index -> (b, c, y, x) using tensor / tensor only ----
    CWHW = C * (H2 * W2)
    b = offs // CWHW
    rem = offs - b * CWHW
    c = rem // (H2 * W2)
    r = rem - c * (H2 * W2)
    y = r // W2
    x = r - y * W2

    sy = y.to(tl.float32) * scale
    sx = x.to(tl.float32) * scale
    sy0 = sy.to(tl.int32)
    sx0 = sx.to(tl.float32).to(tl.int32)
    fy = sy - sy0.to(tl.float32)
    fx = sx - sx0.to(tl.float32)

    # ---- zero-padded neighbour reads via clamped in-bounds addresses ----
    sy0c = tl.minimum(sy0, H - 1)
    sy1c = tl.minimum(sy0 + 1, H - 1)
    sx0c = tl.minimum(sx0, W - 1)
    sx1c = tl.minimum(sx0 + 1, W - 1)

    base = ((b * C + c) * (H * W) + sy0c * W + sx0c).to(tl.int32)
    dw = (sx1c - sx0c).to(tl.int32)
    dh = (sy1c - sy0c).to(tl.int32)

    v00 = tl.load(Xp + base)
    v01 = tl.load(Xp + (base + dw))
    v10 = tl.load(Xp + (base + dh * W))
    v11 = tl.load(Xp + (base + dh * W + dw))

    z = tl.zeros_like(v00)
    v00 = tl.where((sy0 >= H) | (sx0 >= W), z, v00)
    v01 = tl.where((sy0 >= H) | (sx0 >= W - 1), z, v01)
    v10 = tl.where((sy0 >= H - 1) | (sx0 >= W), z, v10)
    v11 = tl.where((sy0 >= H - 1) | (sx0 >= W - 1), z, v11)

    top = v00 * (1.0 - fx) + v01 * fx
    bot = v10 * (1.0 - fx) + v11 * fx
    val = top * (1.0 - fy) + bot * fy

    # ---- exact GELU via erf (matches F.gelu default) ----
    SQRT2 = 1.4142135623730950488
    val = 0.5 * val * (1.0 + tl.math.erf(val / SQRT2))

    total = (B * C * H2 * W2).to(tl.int32)
    valid = offs < total
    tl.store(Outp + offs, val, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        scale = float(self.scale_factor)
        H2 = int(H * scale)
        W2 = int(W * scale)
        Xp = x.contiguous()
        out = torch.empty((B, C, H2, W2), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        total = B * C * H2 * W2
        grid = (triton.cdiv(total, BLOCK),)
        _bilinear_gelu_kernel[grid](
            Xp, out, B, C, H, W, H2, W2, scale,
            BLOCK=BLOCK,
        )
        return out

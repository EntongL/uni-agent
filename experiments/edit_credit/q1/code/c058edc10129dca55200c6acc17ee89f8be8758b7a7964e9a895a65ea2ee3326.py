import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gelu(x):
    # tanh approximation of GELU
    return 0.5 * x * (1.0 + tl.math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@triton.jit
def _bilinear_gelu_kernel(Xp, Outp,
                          C, H, W, H2, W2, scale,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    HW2 = (H2 * W2).to(tl.int32)
    C2 = C.to(tl.int32)
    CW2 = (C * W2).to(tl.int32)
    WHW = (W * H).to(tl.int32)
    HW = (H * W).to(tl.int32)
    total = (C * HW2).to(tl.int32)

    valid = offs < total

    b = offs // CW2
    rem = offs - b * CW2
    c = rem // W2
    hw2 = rem - c * W2
    y = hw2 // W2
    x = hw2 - y * W2

    src_y = y.to(tl.float32) * scale
    src_x = x.to(tl.float32) * scale

    sy0 = src_y.to(tl.int32)
    sx0 = src_x.to(tl.int32)
    sy1 = sy0 + 1
    sx1 = sx0 + 1

    fy = src_y - sy0.to(tl.float32)
    fx = src_x - sx0.to(tl.float32)

    base = (b * WHW + c * H).to(tl.int32)
    p00 = base + sy0 * W + sx0
    p01 = base + sy0 * W + sx1
    p10 = base + sy1 * W + sx0
    p11 = base + sy1 * W + sx1

    inb = valid & (sy1 < H) & (sx1 < W)
    in00 = valid & (sy0 < H) & (sx0 < W)
    in01 = valid & (sy0 < H) & (sx1 < W)
    in10 = valid & (sy1 < H) & (sx0 < W)

    v00 = tl.load(Xp + p00, mask=in00, other=0.0)
    v01 = tl.load(Xp + p01, mask=in01, other=0.0)
    v10 = tl.load(Xp + p10, mask=in10, other=0.0)
    v11 = tl.load(Xp + p11, mask=in11, other=0.0)

    top = v00 * (1.0 - fx) + v01 * fx
    bot = v10 * (1.0 - fx) + v11 * fx
    val = top * (1.0 - fy) + bot * fy

    val = _gelu(val)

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
        out = torch.empty((B, C, H2, W2), device=x.device, dtype=x.dtype)

        Xp = x.contiguous()

        BLOCK = 1024
        total = C * H2 * W2
        grid = (triton.cdiv(total, BLOCK),)
        _bilinear_gelu_kernel[grid](
            Xp, out, C, H, W, H2, W2, scale,
            BLOCK=BLOCK,
        )
        return out

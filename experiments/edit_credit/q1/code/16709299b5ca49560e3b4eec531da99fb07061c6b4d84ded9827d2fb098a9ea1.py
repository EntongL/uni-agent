import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    Xp, Wp, Op,
    C, H, W,
    TILE_C: tl.constexpr, TILE_H: tl.constexpr, TILE_W: tl.constexpr,
):
    b = tl.program_id(0)
    # 3D block [C, H, W]; base offset for batch b is b*C*H*W
    base = b * C * H * W
    c = tl.arange(0, TILE_C)
    h = tl.arange(0, TILE_H)
    w = tl.arange(0, TILE_W)
    mask = (c[:, None, None] < C) & (h[None, :, None] < H) & (w[None, None, :] < W)

    # element offset for [c, h, w]: c*(H*W) + h*W + w
    off = c[:, None, None] * (H * W) + h[None, :, None] * W + w[None, None, :]

    x = tl.load(Xp + base + off, mask=mask, other=0.0)
    wv = tl.load(Wp + tl.arange(0, TILE_C), mask=(tl.arange(0, TILE_C) < C), other=0.0)
    wv = tl.where(tl.arange(0, TILE_C)[:, None, None] < C, wv[:, None, None], 0.0)

    # PReLU: x*w + min(x,0)*(1-w)
    y = x * wv + tl.minimum(x, 0.0) * (1.0 - wv)

    # L2 norm over channels (axis 0)
    norm = tl.sqrt(tl.sum(y * y, axis=0) + 1e-12)  # shape [TILE_H, TILE_W]
    out = y / norm[None, :, :]
    tl.store(Op + base + off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        TC = triton.next_power_of_2(C)
        TH = triton.next_power_of_2(H)
        TW = triton.next_power_of_2(W)
        grid = (B,)
        _prelu_normalize_kernel[grid](x, self.weight, out, C, H, W,
                                      TILE_C=TC, TILE_H=TH, TILE_W=TW)
        return out

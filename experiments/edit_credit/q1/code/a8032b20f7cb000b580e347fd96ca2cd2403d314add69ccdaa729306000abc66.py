import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    Xp, Wp, Op,
    C, HW,
    TILE_C: tl.constexpr, TILE_HW: tl.constexpr,
):
    b = tl.program_id(0)
    base = b * C * HW
    c = tl.arange(0, TILE_C)
    hw = tl.arange(0, TILE_HW)
    mask_c = c < C
    mask = mask_c[:, None] & (hw[None, :] < HW)

    # 2D [C, HW]: row stride HW (contiguous across HW), col stride 1
    off = c[:, None] * HW + hw[None, :]
    x = tl.load(Xp + base + off, mask=mask, other=0.0)

    wv = tl.load(Wp + tl.arange(0, TILE_C), mask=(tl.arange(0, TILE_C) < C), other=0.0)
    wv = tl.where(mask_c[:, None], wv[:, None], 0.0)

    # PReLU: x*w + min(x,0)*(1-w)
    y = x * wv + tl.minimum(x, 0.0) * (1.0 - wv)

    # L2 norm over channels (axis 0)
    norm = tl.sqrt(tl.sum(y * y, axis=0) + 1e-12)  # shape [TILE_HW]
    out = y / norm[None, :]
    tl.store(Op + base + off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.weight = nn.Parameter(torch.full((num_parameters,), init, dtype=torch.float32))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        TC = triton.next_power_of_2(C)
        THW = triton.next_power_of_2(HW)
        grid = (B,)
        _prelu_normalize_kernel[grid](x, self.weight, out, C, HW,
                                      TILE_C=TC, TILE_HW=THW)
        return out

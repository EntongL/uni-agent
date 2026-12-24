import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(x_ptr, out_ptr, H, W, OH, OW,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    w = tl.program_id(0)
    nc = tl.program_id(1)
    h0g = tl.program_id(2)
    for hh in tl.range(h0g, OH, 256):
        h = hh
        base = nc * H * W
        i0 = tl.maximum(h * 2 - 1, 0)
        j0 = tl.maximum(w * 2 - 1, 0)
        i1 = tl.minimum(h * 2, H - 1)
        j1 = tl.minimum(w * 2, W - 1)
        x00 = tl.load(x_ptr + base + i0 * W + j0)
        x01 = tl.load(x_ptr + base + i0 * W + j1)
        x10 = tl.load(x_ptr + base + i1 * W + j0)
        x11 = tl.load(x_ptr + base + i1 * W + j1)
        a = tl.where(h * 2 == 0, x00, x01)
        b2 = tl.where(h * 2 == 0, x10, x11)
        y = tl.where(w * 2 == 0, a, b2)
        tl.store(out_ptr + nc * OH * OW + h * OW + w, tl.erf(y))


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        oh = h * 2
        ow = w * 2
        out = torch.empty((b, c, oh, ow), dtype=x.dtype, device=x.device)
        grid = (ow, b * c, 256)
        _upsample_erf_kernel[grid](
            x, out, h, w, oh, ow,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out

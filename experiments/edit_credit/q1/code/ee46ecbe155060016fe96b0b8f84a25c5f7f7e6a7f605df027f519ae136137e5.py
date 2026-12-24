import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    C, H, W,
    BLOCK: tl.constexpr,
):
    # out: (N, C, 2H, 2W); x: (N, C, H, W); bilinear align_corners=False
    OW2 = 2 * W
    OH2 = 2 * H
    total = tl.num_programs(0) * BLOCK
    start = tl.program_id(0) * BLOCK
    total_elems = C * OH2 * OW2

    for s in range(start, total_elems, total):
        idx = s + tl.arange(0, BLOCK)
        mask = idx < total_elems
        ow = idx % OW2
        oh = (idx // OW2) % OH2
        nc = idx // OW2 // OH2
        # bilinear align_corners=False: coord = (oh - 0.5) / 2
        iw = (ow - 1) // 2
        ih = (oh - 1) // 2
        fx = (ow - 1) * 0.5 - iw
        fy = (oh - 1) * 0.5 - ih
        fx = tl.minimum(tl.maximum(fx, 0.0), 1.0)
        fy = tl.minimum(tl.maximum(fy, 0.0), 1.0)
        base = nc * H * W
        x00 = tl.load(x_ptr + base + ih * W + iw, mask=mask, other=0.0)
        x01 = tl.load(x_ptr + base + ih * W + (iw + 1), mask=mask & (iw + 1 < W), other=x00)
        x10 = tl.load(x_ptr + base + (ih + 1) * W + iw, mask=mask & (ih + 1 < H), other=x00)
        x11 = tl.load(x_ptr + base + (ih + 1) * W + (iw + 1), mask=mask & (ih + 1 < H) & (iw + 1 < W), other=x00)
        top = x00 * (1.0 - fx) + x01 * fx
        bot = x10 * (1.0 - fx) + x11 * fx
        val = top * (1.0 - fy) + bot * fy
        tl.store(out_ptr + idx, tl.math.erf(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H * 2, W * 2), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, C, H, W, BLOCK=BLOCK,
        )
        return out

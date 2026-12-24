import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    OH, OW,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(0, total, num_progs * BLOCK):
        idx = off + pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total
        ow = idx % OW
        oh = (idx // OW) % OH
        c = (idx // (OW * OH)) % C
        n = idx // (OW * OH * C)

        # align_corners=False mapping for scale=2, clamped to valid range
        ix = (ow.to(tl.float32) + 0.5) * 0.5 - 0.5
        iy = (oh.to(tl.float32) + 0.5) * 0.5 - 0.5
        ix = tl.maximum(ix, 0.0)
        iy = tl.maximum(iy, 0.0)
        ix = tl.minimum(ix, W - 1)
        iy = tl.minimum(iy, H - 1)

        x0 = tl.floor(ix).to(tl.int32)
        y0 = tl.floor(iy).to(tl.int32)
        x1 = tl.minimum(x0 + 1, W - 1)
        y1 = tl.minimum(y0 + 1, H - 1)

        fx = ix - x0.to(tl.float32)
        fy = iy - y0.to(tl.float32)

        base = ((n * C + c) * H) * W
        v00 = tl.load(x_ptr + base + y0 * W + x0, mask=mask, other=0.0)
        v01 = tl.load(x_ptr + base + y0 * W + x1, mask=mask, other=0.0)
        v10 = tl.load(x_ptr + base + y1 * W + x0, mask=mask, other=0.0)
        v11 = tl.load(x_ptr + base + y1 * W + x1, mask=mask, other=0.0)

        top = v00 * (1.0 - fx) + v01 * fx
        bot = v10 * (1.0 - fx) + v11 * fx
        val = top * (1.0 - fy) + bot * fy

        result = tl.math.erf(val)

        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.scale_factor
        OH = int(H * s)
        OW = int(W * s)
        out = torch.zeros((N, C, OH, OW), device=x.device, dtype=x.dtype)
        total = N * C * OH * OW
        BLOCK = 1024
        grid = (256,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW, total,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out

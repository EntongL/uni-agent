import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_erf_kernel(x_ptr, out_ptr,
                          N, C, H, W, OH, OW,
                          scale, total,
                          BLOCK: tl.constexpr):
    start = tl.program_id(0)
    step = tl.num_programs(0)
    for base in range(start, total, step):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        o = idx // (OH * OW)
        n = o // C
        c = o % C
        hw = idx % (OH * OW)
        oy = hw // OW
        ox = hw % OW

        iy0 = (oy - 1).to(tl.float32) / scale
        ix0 = (ox - 1).to(tl.float32) / scale
        iy0f = tl.maximum(tl.minimum(iy0, H - 1), 0)
        ix0f = tl.maximum(tl.minimum(ix0, W - 1), 0)
        iy1 = tl.minimum(iy0f + 1, H - 1)
        ix1 = tl.minimum(ix0f + 1, W - 1)

        fy = iy0f - tl.floor(iy0f)
        fx = ix0f - tl.floor(ix0f)
        iy0i = tl.floor(iy0f).to(tl.int32)
        ix0i = tl.floor(ix0f).to(tl.int32)
        iy1i = iy1.to(tl.int32)
        ix1i = ix1.to(tl.int32)

        basec = (n * C + c) * H * W
        v00 = tl.load(x_ptr + basec + iy0i * W + ix0i, mask=mask, other=0.0)
        v01 = tl.load(x_ptr + basec + iy0i * W + ix1i, mask=mask, other=0.0)
        v10 = tl.load(x_ptr + basec + iy1i * W + ix0i, mask=mask, other=0.0)
        v11 = tl.load(x_ptr + basec + iy1i * W + ix1i, mask=mask, other=0.0)

        top = v00 * (1 - fx) + v01 * fx
        bot = v10 * (1 - fx) + v11 * fx
        val = top * (1 - fy) + bot * fy

        result = tl.math.erf(val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        scale = self.scale_factor
        OH = int(H * scale)
        OW = int(W * scale)
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.float32)
        total = N * C * OH * OW
        BLOCK = 1024
        grid = (256,)
        _bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW, scale, total,
            BLOCK=BLOCK,
        )
        return out

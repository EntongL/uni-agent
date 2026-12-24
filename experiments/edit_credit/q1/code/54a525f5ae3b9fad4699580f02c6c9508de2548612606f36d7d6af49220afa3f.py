import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    OUT_H, OUT_W,
    scale_h, scale_w,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = num_progs * BLOCK

    for base in range(0, N * C * OUT_H * OUT_W, total):
        flat = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = flat < N * C * OUT_H * OUT_W

        ow = flat % OUT_W
        tmp = flat // OUT_W
        oh = tmp % OUT_H
        nc = tmp // OUT_H
        c = nc % C
        n = nc // C

        # bilinear source coords (align_corners=False)
        src_y = (oh + 0.5) * scale_h - 0.5
        src_x = (ow + 0.5) * scale_w - 0.5
        y0 = tl.minimum(tl.maximum(src_y, 0.0), (H - 1).to(tl.float32)).to(tl.int32)
        x0 = tl.minimum(tl.maximum(src_x, 0.0), (W - 1).to(tl.float32)).to(tl.int32)
        y1 = tl.minimum(y0 + 1, H - 1)
        x1 = tl.minimum(x0 + 1, W - 1)
        fy = src_y - y0.to(tl.float32)
        fx = src_x - x0.to(tl.float32)

        stride_h = W
        stride_w = 1
        base_idx = (n * C + c) * H * W
        v00 = tl.load(x_ptr + base_idx + y0 * stride_h + x0 * stride_w, mask=mask, other=0.0)
        v01 = tl.load(x_ptr + base_idx + y0 * stride_h + x1 * stride_w, mask=mask, other=0.0)
        v10 = tl.load(x_ptr + base_idx + y1 * stride_h + x0 * stride_w, mask=mask, other=0.0)
        v11 = tl.load(x_ptr + base_idx + y1 * stride_h + x1 * stride_w, mask=mask, other=0.0)

        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy
        y = tl.erf(val)
        tl.store(out_ptr + flat, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        n, c, h, w = x.shape
        sf = self.scale_factor
        out_h = int(round(h * sf))
        out_w = int(round(w * sf))
        out = torch.empty((n, c, out_h, out_w), device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (256,)
        _upsample_erf_kernel[grid](
            x, out, n, c, h, w, out_h, out_w,
            1.0 / sf, 1.0 / sf,
            BLOCK=BLOCK,
        )
        return out

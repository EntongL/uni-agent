import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bucketize_kernel(
    x_ptr, out_ptr, b_ptr,
    B, C, H, W,
    scale,
    NB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = B * C * (H * scale) * (W * scale)
    mask = offs < total

    # decompose linear index into (b, c, oh, ow)
    ohw = W * scale
    b = offs // (C * ohw * ohw)
    rem = offs % (C * ohw * ohw)
    c = rem // (ohw * ohw)
    rem2 = rem % (ohw * ohw)
    oh = rem2 // ohw
    ow = rem2 % ohw

    # bilinear source coords (align_corners=False)
    src_h = (oh + 0.5) / scale - 0.5
    src_w = (ow + 0.5) / scale - 0.5
    h0 = tl.floor(src_h).to(tl.int32)
    w0 = tl.floor(src_w).to(tl.int32)
    h1 = h0 + 1
    w1 = w0 + 1
    h0c = tl.maximum(tl.minimum(h0, H - 1), 0)
    h1c = tl.maximum(tl.minimum(h1, H - 1), 0)
    w0c = tl.maximum(tl.minimum(w0, W - 1), 0)
    w1c = tl.maximum(tl.minimum(w1, W - 1), 0)
    wh = src_h - h0
    ww = src_w - w0

    base = (b * C + c) * H * W
    v00 = tl.load(x_ptr + base + h0c * W + w0c, mask=mask, other=0.0)
    v01 = tl.load(x_ptr + base + h0c * W + w1c, mask=mask, other=0.0)
    v10 = tl.load(x_ptr + base + h1c * W + w0c, mask=mask, other=0.0)
    v11 = tl.load(x_ptr + base + h1c * W + w1c, mask=mask, other=0.0)

    top = v00 * (1.0 - ww) + v01 * ww
    bot = v10 * (1.0 - ww) + v11 * ww
    val = top * (1.0 - wh) + bot * wh

    # bucketize: count of boundaries strictly less than val
    idx = tl.arange(0, NB)
    bounds = tl.load(b_ptr + idx)
    cnt = tl.sum((val[:, None] > bounds[None, :]).to(tl.int32), axis=1)

    tl.store(out_ptr + offs, cnt, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mode, scale_factor, input_size, bucket_boundaries):
        super().__init__()
        self.mode = mode
        self.scale_factor = scale_factor
        self.input_size = input_size
        self.bucket_boundaries = nn.Parameter(
            torch.tensor(bucket_boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        B, C, H, W = x.shape
        scale = self.scale_factor
        nb = self.bucket_boundaries.shape[0]
        out = torch.empty((B, C, H * scale, W * scale), dtype=x.dtype, device=x.device)
        total = B * C * (H * scale) * (W * scale)
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _upsample_bucketize_kernel[grid](
            x, out, self.bucket_boundaries,
            B, C, H, W, scale, nb,
            BLOCK=BLOCK,
        )
        return out

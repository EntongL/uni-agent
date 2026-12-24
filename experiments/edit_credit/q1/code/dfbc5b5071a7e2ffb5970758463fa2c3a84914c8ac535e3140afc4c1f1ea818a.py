import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bucketize_kernel(
    X, BND, OUT,
    C, H, W,
    NH, NW,
    scale,
    NB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    total = C * NH * NW
    offs = pid_s * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # decompose flat (c, oh, ow) within one batch
    ow = offs % NW
    tmp = offs // NW
    oh = tmp % NH
    c = tmp // NH

    # bilinear source coords, align_corners=False (matches nn.Upsample default)
    # src = (dst + 0.5) / scale - 0.5
    sh = (oh + 0.5) * (1.0 / scale) - 0.5
    sw = (ow + 0.5) * (1.0 / scale) - 0.5
    h0 = tl.floor(sh).to(tl.int32)
    w0 = tl.floor(sw).to(tl.int32)
    h1 = h0 + 1
    w1 = w0 + 1
    wh = sh - h0
    ww = sw - w0

    # clamp both lower and upper bounds to the valid source range
    h0c = tl.maximum(tl.minimum(h0, H - 1), 0)
    h1c = tl.maximum(tl.minimum(h1, H - 1), 0)
    w0c = tl.maximum(tl.minimum(w0, W - 1), 0)
    w1c = tl.maximum(tl.minimum(w1, W - 1), 0)

    stride_c = H * W
    stride_h = W

    # guard every index so masked lanes never touch out-of-bounds memory
    base = X + pid_b * (C * stride_c) + c * stride_c
    v00 = tl.load(base + h0c * stride_h + w0c, mask=mask, other=0.0)
    v01 = tl.load(base + h0c * stride_h + w1c, mask=mask, other=0.0)
    v10 = tl.load(base + h1c * stride_h + w0c, mask=mask, other=0.0)
    v11 = tl.load(base + h1c * stride_h + w1c, mask=mask, other=0.0)

    whf = wh.to(tl.float32)
    wwf = ww.to(tl.float32)

    top = v00 * (1.0 - wwf) + v01 * wwf
    bot = v10 * (1.0 - wwf) + v11 * wwf
    val = top * (1.0 - whf) + bot * whf

    # bucketize == searchsorted(boundaries, val, right=False)
    # = count of boundaries strictly less than val
    cnt = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in tl.static_range(NB):
        bnd = tl.load(BND + i)
        cnt += (bnd < val).to(tl.int32)

    out_base = OUT + pid_b * (C * NH * NW)
    out_ptr = out_base + c * (NH * NW) + oh * NW + ow
    tl.store(out_ptr, cnt, mask=mask)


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
        s = self.scale_factor
        NH = H * s
        NW = W * s
        NB = self.bucket_boundaries.numel()

        out = torch.empty((B, C, NH, NW), dtype=torch.int64, device=x.device)

        BLOCK = 1024
        total = C * NH * NW
        grid = (B, triton.cdiv(total, BLOCK))
        _upsample_bucketize_kernel[grid](
            x, self.bucket_boundaries, out,
            C, H, W, NH, NW,
            float(s),
            NB=NB,
            BLOCK=BLOCK,
        )
        return out

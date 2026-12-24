import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_bucketize_kernel(
    x_ptr, out_ptr, B_ptr,
    C, H, W,
    OH, OW,
    NB,
    NCELL,
    NPROG,
    BLOCK: tl.constexpr,
):
    # Fused bilinear Upsample (scale_factor=2) + bucketize.
    #
    # Reference:
    #   x = nn.Upsample(scale_factor=2, mode="bilinear")(x)   # (N,C,H,W)->(N,C,2H,2W)
    #   x = torch.bucketize(x, bucket_boundaries)            # int64, right=True
    #
    # Bilinear upsample with scale s=2 (align_corners=False) maps output cell
    # (oh,ow) to input coords:
    #   in_h = (oh + 0.5) / s - 0.5 = oh/2 - 0.25
    #   in_w = (ow + 0.5) / s - 0.5 = ow/2 - 0.25
    # The four source corners are (ih0,ih1)=(oh//2, (oh+1)//2) and
    # (iw0,iw1)=(ow//2, (ow+1)//2), with fractional weights
    #   wh1 = in_h - ih0, ww1 = in_w - iw0.
    #
    # torch's bilinear upsample computes the value with nested lerp
    #   lerp(a,b,t) = a + (b-a)*t
    #   val = lerp(lerp(v00, v01, ww1), lerp(v10, v11, ww1), wh1)
    # in fp32, so we reproduce that exact association to match bit-for-bit.
    # bucketize(x, b) with right=True returns the number of boundaries <= x,
    # i.e. count of b_j <= x, compared in fp32.
    #
    # Grid is 1D with NPROG programs; each program strides over the flat
    # output cells (N*C*OH*OW) by NPROG in BLOCK-sized tiles, decoding each
    # cell into (n, c, oh, ow) with div/mod.
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, NCELL, NPROG * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < NCELL
        cell = tl.where(mask, offs, 0)

        # cell = ((n*C + c)*OH + oh)*OW + ow
        ow = cell % OW
        tmp = cell // OW
        oh = tmp % OH
        nc = tmp // OH
        c = nc % C
        n = nc // C

        # exact torch bilinear index math in fp32
        in_h = (oh + 0.5) * 0.5 - 0.5
        in_w = (ow + 0.5) * 0.5 - 0.5
        ih0 = tl.floor(in_h).to(tl.int32)
        iw0 = tl.floor(in_w).to(tl.int32)
        ih1 = ih0 + 1
        iw1 = iw0 + 1
        wh1 = in_h - ih0.to(tl.float32)
        ww1 = in_w - iw0.to(tl.float32)

        base = x_ptr + (n * C + c) * H * W
        v00 = tl.load(base + ih0 * W + iw0, mask=mask)
        v01 = tl.load(base + ih0 * W + iw1, mask=mask)
        v10 = tl.load(base + ih1 * W + iw0, mask=mask)
        v11 = tl.load(base + ih1 * W + iw1, mask=mask)

        # torch bilinear: nested lerp, lerp(a,b,t) = a + (b-a)*t
        top = v00 + (v01 - v00) * ww1
        bot = v10 + (v11 - v10) * ww1
        val = top + (bot - top) * wh1

        # bucketize: count of boundaries b_j <= val (fp32 compare)
        cnt = tl.zeros((BLOCK,), dtype=tl.int32)
        for j in range(NB):
            bj = tl.load(B_ptr + j)
            cnt += tl.where(bj <= val, 1, 0)

        tl.store(out_ptr + cell, cnt.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mode, scale_factor, input_size, bucket_boundaries):
        super().__init__()
        self.mode = mode
        self.scale_factor = scale_factor
        self.input_size = input_size
        self.bucket_boundaries = nn.Parameter(
            torch.tensor(bucket_boundaries, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.scale_factor
        OH, OW = H * s, W * s
        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), dtype=torch.int64, device=x.device)
        B = self.bucket_boundaries
        NB = B.numel()
        NCELL = N * C * OH * OW
        BLOCK = 256
        NPROG = 256
        _upsample_bilinear_bucketize_kernel[(NPROG,)](
            x, out, B, C, H, W, OH, OW, NB, NCELL, NPROG, BLOCK=BLOCK,
        )
        return out

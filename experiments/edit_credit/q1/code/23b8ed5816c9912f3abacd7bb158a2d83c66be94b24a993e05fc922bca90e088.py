import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bucketize_kernel(
    X, B, OUT,
    C, H, W,
    NH, NW,
    NB,
    scale,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    h = tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)

    oh = h[:, None]
    ow = w[None, :]

    src_h = oh * scale
    src_w = ow * scale
    h0 = tl.floor(src_h).to(tl.int32)
    w0 = tl.floor(src_w).to(tl.int32)
    h1 = h0 + 1
    w1 = w0 + 1
    wh = src_h - h0
    ww = src_w - w0

    h0c = tl.minimum(h0, H - 1)
    h1c = tl.minimum(h1, H - 1)
    w0c = tl.minimum(w0, W - 1)
    w1c = tl.minimum(w1, W - 1)

    stride_c = H * W
    stride_h = W

    base = X + b * (C * stride_c) + c * stride_c

    mask_h = h[:, None] < NH
    mask_w = w[None, :] < NW
    mask = mask_h & mask_w

    v00 = tl.load(base + h0c[:, None] * stride_h + w0c[None, :], mask=mask, other=0.0)
    v01 = tl.load(base + h0c[:, None] * stride_h + w1c[None, :], mask=mask, other=0.0)
    v10 = tl.load(base + h1c[:, None] * stride_h + w0c[None, :], mask=mask, other=0.0)
    v11 = tl.load(base + h1c[:, None] * stride_h + w1c[None, :], mask=mask, other=0.0)

    whf = wh.to(tl.float32)[:, None]
    wwf = ww.to(tl.float32)[None, :]

    top = v00 * (1.0 - wwf) + v01 * wwf
    bot = v10 * (1.0 - wwf) + v11 * wwf
    val = top * (1.0 - whf) + bot * whf

    bi = tl.arange(0, BLOCK_B)
    bnd = tl.load(B + bi, mask=bi < NB, other=float("inf"))
    bnd = bnd[None, None, :]
    cnt = tl.sum((val[:, :, None] < bnd).to(tl.int32), axis=2)

    out_base = OUT + b * (C * NH * NW) + c * (NH * NW)
    out_ptr = out_base + oh * NW + ow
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

        BH = max(1, triton.next_power_of_2(NH))
        BW = max(1, triton.next_power_of_2(NW))
        BB = max(1, triton.next_power_of_2(NB))

        grid = (B * C,)
        _upsample_bucketize_kernel[grid](
            x, self.bucket_boundaries, out,
            C, H, W, NH, NW, NB,
            float(s),
            BLOCK_H=BH, BLOCK_W=BW, BLOCK_B=BB,
        )
        return out

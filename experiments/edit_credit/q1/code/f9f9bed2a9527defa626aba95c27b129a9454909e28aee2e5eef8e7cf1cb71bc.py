import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixel_shuffle_bucketize_kernel(
    x_ptr,
    b_ptr,
    out_ptr,
    B, C, H, W,
    r,
    NB,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < NB

    # output element index -> (b, c, oh, ow)
    ow = offs % W
    t1 = offs // W
    oh = t1 % H
    t2 = t1 // H
    c = t2 % C
    b = t2 // C

    # input channel = c * r^2 + (oh % r) * r + (ow % r)
    in_c = c * (r * r) + (oh % r) * r + (ow % r)
    ih = oh // r
    iw = ow // r

    # input flat index: ((b * C_in + in_c) * H + ih) * W + iw, C_in = C * r^2
    in_idx = ((b * (C * r * r) + in_c) * H + ih) * W + iw

    val = tl.load(x_ptr + in_idx, mask=mask)

    # bucketize: count of boundaries strictly less than val
    b0 = tl.load(b_ptr + 0, mask=mask)
    b1 = tl.load(b_ptr + 1, mask=mask)
    b2 = tl.load(b_ptr + 2, mask=mask)
    b3 = tl.load(b_ptr + 3, mask=mask)
    b4 = tl.load(b_ptr + 4, mask=mask)

    cnt = (val > b0).to(tl.int32) + (val > b1).to(tl.int32) + (val > b2).to(tl.int32) \
        + (val > b3).to(tl.int32) + (val > b4).to(tl.int32)

    tl.store(out_ptr + offs, cnt, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, boundaries):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.boundaries = nn.Parameter(
            torch.tensor(boundaries, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x):
        B, Cin, H, W = x.shape
        r = self.upscale_factor
        C = Cin // (r * r)
        out = torch.empty((B, C, r * H, r * W), dtype=torch.int64, device=x.device)
        NB = B * C * (r * H) * (r * W)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(NB, BLOCK_SIZE),)
        _pixel_shuffle_bucketize_kernel[grid](
            x, self.boundaries, out,
            B, C, H, W, r, NB,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

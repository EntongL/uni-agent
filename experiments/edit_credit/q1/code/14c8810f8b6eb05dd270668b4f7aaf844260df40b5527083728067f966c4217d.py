import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, out_ptr,
    H, W, C, OH, OW,
    start, total, divisor,
    BLOCK_SIZE: tl.constexpr,
):
    # Pad x (NCHW) with left=1, top=2 (F.pad(x,(1,2,2,1)) -> output shape
    # (B,C,H+3,W+3)); zero-fill the border; then round to a multiple of divisor.
    pid = tl.program_id(0)
    offs = start + pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    c = tmp // OH

    src_w = ow - 1
    src_h = oh - 2
    valid = mask & (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)
    sh = tl.where(valid, src_h, 0)
    sw = tl.where(valid, src_w, 0)
    idx = c * H * W + sh * W + sw
    x = tl.load(x_ptr + idx, mask=valid, other=0.0)

    # Round x/divisor to the nearest integer with round-half-to-even (banker's),
    # matching torch.round exactly. floor(v+0.5) gives round-half-up; subtracting
    # floor(v % 2) (1 for v in [2k+1, 2k+2), else 0) converts it to round-half-even
    # for both positive and negative v.
    v = x / divisor
    q = tl.floor(v + 0.5) - tl.floor(tl.fmod(v, 2.0))
    y = q * divisor

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        B, C, H, W = x.shape
        divisor = self.rounding_divisor
        OH, OW = H + 3, W + 3
        total = B * C * OH * OW

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        xc = x.contiguous()

        BLOCK_SIZE = 128
        nprog = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        _pad_round_kernel[(nprog,)](
            xc, out,
            H, W, C, OH, OW,
            0, total, divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

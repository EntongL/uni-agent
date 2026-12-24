import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                     B, C, H, W, OH, OW,
                     TOP, BOT, LEFT, RIGHT,
                     BLOCK_SIZE: tl.constexpr):
    # Clean pad+sign: interior = sign(x); pad region = exactly 0.
    # The pad region is written 0.0 via the masked store, so no uninitialized
    # device memory leaks into the output (unlike fused CANN F.pad+sign, whose
    # zero-padding path leaves stale bits in the pad region and then signs them).
    dt = out_ptr.dtype.element_ty
    pos = tl.full((BLOCK_SIZE,), 1, dtype=dt)
    neg = -pos
    zero = pos * 0

    start = tl.program_id(0) * BLOCK_SIZE
    nprog = tl.num_programs(0)
    total = B * C * OH * OW

    for start in tl.range(start, total, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total

        # out element -> (b, c, oh, ow)  (row-major, OW fastest)
        ow = offs % OW
        tmp = offs // OW
        oh = tmp % OH
        tmp = tmp // OH
        c = tmp % C
        b = tmp // C

        # interior mask: inside the padded border and within valid x range
        inb = (mask &
               (oh >= TOP) & (oh < TOP + H) &
               (ow >= LEFT) & (ow < LEFT + W))

        # safe in-bounds index for the masked load (pad -> x[0,0,0,0])
        ih = oh - TOP
        iw = ow - LEFT
        safe_oh = tl.where(inb, ih, 0)
        safe_iw = tl.where(inb, iw, 0)
        in_off = ((b * C + c) * H + safe_oh) * W + safe_iw

        val = tl.load(x_ptr + in_off, mask=inb, other=0.0)
        # fp16/fp32 sign: positive -> +1, negative -> -1, zero -> 0
        sign = tl.where(val > 0, pos, tl.where(val < 0, neg, zero))
        res = tl.where(inb, sign, zero)

        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        left, right, top, bottom = self.value
        B, C, H, W = x.shape
        OH = H + top + bottom
        OW = W + left + right

        x = x.contiguous()
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        # Fixed 256-program grid, tile-loop with tl.num_programs(0).
        BLOCK_SIZE = 256
        NUM_PROGS = 256
        grid = (NUM_PROGS,)
        _pad_sign_kernel[grid](x, out,
                               B, C, H, W, OH, OW,
                               top, bottom, left, right,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out

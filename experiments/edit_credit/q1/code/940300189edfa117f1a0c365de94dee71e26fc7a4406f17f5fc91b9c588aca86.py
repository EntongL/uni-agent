import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                     C, H, W, OH, OW, TOP, LEFT,
                     BLOCK_SIZE: tl.constexpr):
    # 256-program persistent kernel; each program loops tiles via
    # tl.range(start, total, num_programs*BLOCK_SIZE) with an explicit
    # block-typed tl.arange (as in the known-good form), so the offset is a
    # real integer tensor (not a python list) and the grid stays < 65535.
    C_i = tl.cast(C, tl.int32); H_i = tl.cast(H, tl.int32); W_i = tl.cast(W, tl.int32)
    OH_i = tl.cast(OH, tl.int32); OW_i = tl.cast(OW, tl.int32)
    TOP_i = tl.cast(TOP, tl.int32); LEFT_i = tl.cast(LEFT, tl.int32)
    H0 = H_i - TOP_i
    W0 = W_i - LEFT_i
    total = C_i * H_i * W_i * (OH_i * OW_i)
    np_ = tl.cast(tl.num_programs(0), tl.int32)

    zero = tl.full((BLOCK_SIZE,), 0.0, dtype=tl.float32)
    one = zero + 1.0
    neg = -one

    for start in tl.range(tl.cast(tl.program_id(0), tl.int32) * BLOCK_SIZE,
                          total, np_ * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        ow = offs % OW_i
        t = offs // OW_i
        oh = t % OH_i
        t = t // OH_i
        c = t % C_i
        b = t // C_i

        inb = (oh >= TOP_i) & (oh < (TOP_i + H_i)) & (ow >= LEFT_i) & (ow < (LEFT_i + W_i))
        safe_oh = tl.where(inb, oh - TOP_i, 0)
        safe_iw = tl.where(inb, ow - LEFT_i, 0)
        in_off = ((b * C_i + c) * H_i + safe_oh) * W_i + safe_iw

        val = tl.load(x_ptr + in_off, mask=inb, other=0.0)
        sign = tl.where(val > 0, one, tl.where(val < 0, neg, zero))
        tl.store(out_ptr + offs, sign)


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

        BLOCK_SIZE = 256
        NUM_PROGS = 256  # fixed grid (per INSTRUCTIONS); coreDim <= 65535
        _pad_sign_kernel[(NUM_PROGS,)](x, out,
                                       C, H, W, OH, OW, top, left,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out

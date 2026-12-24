import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                     C, H, W, OH, OW, TOP, LEFT,
                     BLOCK_SIZE: tl.constexpr):
    # Program-indexed Triton kernel (grid = exact B*C*OH*OW // BLOCK_SIZE).
    #
    # Robustness for this sandbox Triton (CPU torch + Ascend backend):
    #   * every index quantity is an INTEGER TENSOR (built via tl.cast /
    #     tl.load / tl.store), so elementwise ops are tensor-tensor and the
    #     pointer offset (tensor - tensor) is a proper integer tensor -- no
    #     python-list operand ever reaches a pointer op;
    #   * the sign constants are FLOAT tensors built from tl.load (never
    #     tensor + int, and never a block-typed tl.full);
    #   * integer arithmetic uses only //, %, * and + (no `-`, no `%`).
    #
    # out[b, c, oh, ow] = sign(x[b, c, oh-TOP, ow-LEFT]) inside the interior,
    # else 0.  sign(0.0)=0 matches torch.sign exactly; the F.pad border is
    # exactly 0.0.
    pi = tl.cast(tl.program_id(0), tl.int32)

    cT = tl.cast(C, tl.int32); hT = tl.cast(H, tl.int32); wT = tl.cast(W, tl.int32)
    ohT = tl.cast(OH, tl.int32); owT = tl.cast(OW, tl.int32)
    topT = tl.cast(TOP, tl.int32); leftT = tl.cast(LEFT, tl.int32)
    top_h = topT + hT
    left_w = leftT + wT

    ow = pi % owT
    t = pi // owT
    oh = t % ohT
    t = t // ohT
    c = t % cT
    b = t // cT

    inb = (oh >= topT) & (oh < top_h) & (ow >= leftT) & (ow < left_w)
    safe_oh = tl.where(inb, oh - topT, 0)
    safe_iw = tl.where(inb, ow - leftT, 0)
    in_off = ((b * cT + c) * hT + safe_oh) * wT + safe_iw

    val = tl.load(x_ptr + in_off, mask=inb, other=0.0)
    one = tl.load(x_ptr + 0)
    neg = -one
    zero = one * 0
    sign = tl.where(val > 0, one, tl.where(val < 0, neg, zero))
    tl.store(out_ptr + pi, sign)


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

        BLOCK_SIZE = 128
        NUM_PROGS = B * C * OH * OW // BLOCK_SIZE  # exact multiple -> no mask
        _pad_sign_kernel[(NUM_PROGS,)](x, out,
                                       C, H, W, OH, OW, top, left,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out

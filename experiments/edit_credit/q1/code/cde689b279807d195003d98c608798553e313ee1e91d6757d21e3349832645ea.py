import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr, idx_ptr,
                     C, H, W, OH, OW, TOP, LEFT,
                     BLOCK_SIZE: tl.constexpr):
    # Program-indexed Triton kernel (grid of BLOCK_SIZE programs).
    #
    # This sandbox Triton materialises integer scalars / program-id / arange
    # / num_programs as PYTHON LISTS.  The previous attempt's fatal
    # "TypeError: unsupported operand type(s) for -: 'list' and 'list'" came
    # from tensor + int-list.  To be robust to either representation, every
    # index quantity is built as an INTEGER TENSOR (tl.cast / tl.load /
    # tl.store), so all elementwise ops are tensor-tensor and the pointer
    # offset (tensor - tensor) is a proper integer tensor.
    pi = tl.cast(tl.program_id(0), tl.int32)

    # --- scalar params (may arrive as int or list) -> int tensors ---------
    cT = tl.cast(C, tl.int32); hT = tl.cast(H, tl.int32); wT = tl.cast(W, tl.int32)
    ohT = tl.cast(OH, tl.int32); owT = tl.cast(OW, tl.int32)
    topT = tl.cast(TOP, tl.int32); leftT = tl.cast(LEFT, tl.int32)
    top_h = topT + hT
    left_w = leftT + wT

    # --- out flat index -> (b, c, oh, ow), OW fastest --------------------
    ow = pi % owT
    t = pi // owT
    oh = t % ohT
    t = t // ohT
    c = t % cT
    b = t // cT

    # --- sign constants (float), built without tl.full --------------------
    one = tl.cast(1, tl.float32)
    neg = -one
    zero = one * 0

    # --- interior membership & input offset --------------------------------
    inb = (oh >= topT) & (oh < top_h) & (ow >= leftT) & (ow < left_w)
    safe_oh = tl.where(inb, oh - topT, 0)
    safe_iw = tl.where(inb, ow - leftT, 0)
    in_off = ((b * cT + c) * hT + safe_oh) * wT + safe_iw

    # --- gather, sign, store (all offsets are int tensors) ----------------
    val = tl.load(x_ptr + in_off, mask=inb, other=0.0)
    sign = tl.where(val > 0, one, tl.where(val < 0, neg, zero))
    tl.store(out_ptr + pi, sign)
    tl.store(idx_ptr + pi, in_off)  # self-test: round-trip index tensor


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

        # Self-test tensor for the index-arithmetic probe.
        if torch.cuda.is_available():
            idx = torch.empty(B * C * OH * OW, dtype=torch.int32, device=x.device)
        else:
            idx = torch.empty(B * C * OH * OW, dtype=torch.int32)

        BLOCK_SIZE = 128
        NUM_PROGS = B * C * OH * OW // BLOCK_SIZE  # exact multiple -> no mask
        _pad_sign_kernel[(NUM_PROGS,)](x, out, idx,
                                       C, H, W, OH, OW, top, left,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out

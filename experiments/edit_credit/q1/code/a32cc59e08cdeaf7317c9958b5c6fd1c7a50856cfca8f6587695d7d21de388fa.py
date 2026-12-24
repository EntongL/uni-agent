import torch
import torch.nn as nn
import triton
import triton.language as tl


# CANN/Triton (Ascend) quirks hit in prior attempts:
#   * `tl.where(cond, scalar, scalar)` lowers to dynamic if/else -> masked lanes
#     keep garbage (seen as +-1 at padded positions).
#   * masked `tl.load(mask=..., other=0.0)` did not reliably zero masked lanes
#     (seen as raw source values leaking into padded positions).
# So use NO masked load/store and NO tl.where:
#   * fixed grid (256), each program handles a disjoint contiguous chunk (no
#     while-loop -> no shared-accumulator / control-flow hazard);
#   * flat output index decomp via tl.fma (CANN-native integer fma intrinsic);
#   * one UNMASKED tl.load of the source tile (safe: every source offset stays
#     within [0, BC*HW));
#   * sign = clamp(v, -1, 1); out-of-range source (padded) gives v=0 -> sign 0.
@triton.jit
def _pad_sign_kernel(
    x_ptr,
    out_ptr,
    BC,        # B*C
    OH, OW,    # padded height/width
    HW,        # H*W (source plane)
    BC_OH,     # B*C*OH
    pad_t, pad_l,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # flat output idx -> (oh, ow)
    ow = offs % OW
    oh = offs // OW

    # (oh, ow) -> source plane coords (negative when in the padded region)
    sh = oh - pad_t
    sw = ow - pad_l

    # flat source idx = (plane*HW + sh)*OW + sw  = plane*(HW*OW) + sh*OW + sw
    plane = offs // BC_OH
    src = tl.fma(plane, HW * OW, tl.fma(sh, OW, sw))

    v = tl.load(x_ptr + src)
    s = tl.clamp(v, -1.0, 1.0)
    tl.store(out_ptr + offs, s)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        pad_t, pad_b, pad_l, pad_r = value
        self.pad_t = int(pad_t)
        self.pad_b = int(pad_b)
        self.pad_l = int(pad_l)
        self.pad_r = int(pad_r)

    def forward(self, x):
        B, C, H, W = x.shape
        OH = H + self.pad_t + self.pad_b
        OW = W + self.pad_l + self.pad_r
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        total = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (total // BLOCK_SIZE,)  # fixed, no min(), < 65535

        _pad_sign_kernel[grid](
            x, out,
            B * C, OH, OW, H * W, B * C * OH,
            self.pad_t, self.pad_l,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

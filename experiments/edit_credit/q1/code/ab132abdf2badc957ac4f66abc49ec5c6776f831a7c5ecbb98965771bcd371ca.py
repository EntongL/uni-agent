import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   input = torch.ceil(input)
#   input = torch.scatter(input, dim=1, index=index, src=src)
#
# Shapes (from reference):
#   input: (B, C, H, W) float
#   index: (B, 1, H, W) int   (values in [0, C))
#   src:   (B, 1, H, W) float
#
# scatter along dim=1 means, for each (b, h, w):
#   out[b, index[b,0,h,w], h, w] = src[b, 0, h, w]
# and every other channel keeps ceil(input[b, c, h, w]).
#
# We launch one program per (b, h, w) triple and handle all C channels inside.
# C_POW2 is a compile-time (constexpr) power-of-two bound for tl.arange.


@triton.jit
def _ceil_scatter_kernel(
    IN_P,      # *f32  input  (B, C, H, W)
    IDX_P,     # *i32  index  (B, 1, H, W)
    SRC_P,     # *f32  src    (B, 1, H, W)
    OUT_P,     # *f32  out    (B, C, H, W)
    B, H, W,
    HW,        # H*W  (scalar int)
    CW_HW,     # C*H*W  (scalar int) == per-b slab stride in elements
    C_TOK,     # runtime real channel count C
    C_POW2: tl.constexpr,   # compile-time power-of-two >= C for tl.arange
):
    pid_bhw = tl.program_id(0)          # over B*H*W
    b = pid_bhw // HW
    hw = pid_bhw % HW                   # h*W + w

    # index[b, 0, h, w]  and src[b, 0, h, w]: dim1 size 1 -> offset b*HW + hw
    idx_off = b * HW + hw
    sel_c = tl.load(IDX_P + idx_off)                    # scalar selected channel
    sval = tl.load(SRC_P + idx_off).to(tl.float32)      # scalar source value

    # input[b, :, h, w] over channel c: element offset = b*(C*HW) + c*HW + hw
    slab_base = b * CW_HW + hw
    offs_c = tl.arange(0, C_POW2)
    cmask = offs_c < C_TOK
    off = slab_base + offs_c * HW                        # (C_POW2,)

    vals = tl.load(IN_P + off, mask=cmask, other=0.0)
    vals = tl.ceil(vals)

    is_sel = (offs_c == sel_c)
    outv = tl.where(is_sel & cmask, sval, vals)

    tl.store(OUT_P + off, outv, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim, index_shape, src_shape):
        super().__init__()
        self.dim = dim

    def forward(self, input, index, src):
        inp = input
        B, C, H, W = inp.shape
        out = torch.empty_like(inp, memory_format=torch.contiguous_format)
        HW = H * W
        total_bhw = B * HW
        # choose compile-time pow2 bound for the channel vector
        C_POW2 = 1
        while C_POW2 < C:
            C_POW2 *= 2
        _ceil_scatter_kernel[(total_bhw,)](
            inp, index, src, out,
            B, H, W,
            HW, C * HW,
            C, C_POW2,
        )
        return out

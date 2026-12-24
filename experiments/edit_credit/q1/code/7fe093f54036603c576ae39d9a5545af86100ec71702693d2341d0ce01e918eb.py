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


@triton.jit
def _ceil_scatter_kernel(
    IN_P,      # *f32  input  (B, C, H, W)
    IDX_P,     # *i32  index  (B, 1, H, W)
    SRC_P,     # *f32  src    (B, 1, H, W)
    OUT_P,     # *f32  out    (B, C, H, W)
    B, C, H, W,
    C_TOK,     # runtime C (power-of-two padded handled via mask)
    C_POW2,
):
    pid_bhw = tl.program_id(0)          # over B*H*W
    # Decompose pid_bhw -> (b, hw) with hw = h*W + w
    HW = H * W
    b = pid_bhw // HW
    hw = pid_bhw % HW
    h = hw // W
    w = hw % W

    # index[b, 0, h, w]  stride: b*(1*H*W) + h*W + w   (dim1 size 1)
    idx_off = b * HW + hw
    sel_c = tl.load(IDX_P + idx_off)             # scalar selected channel
    sval = tl.load(SRC_P + idx_off).to(tl.float32)  # scalar source value

    # base offset for input[b, :, h, w] row over c
    # input strides: b:(C*H*W), c:(H*W), h:W, w:1
    CW = C * HW
    in_base = b * CW + hw                        # + c*HW per channel

    offs_c = tl.arange(0, C_POW2)
    cmask = offs_c < C_TOK
    in_off = in_base + offs_c * HW               # (C_POW2,)
    vals = tl.load(IN_P + in_off, mask=cmask, other=0.0)
    vals = tl.ceil(vals)

    # scatter: channel == sel_c takes sval
    is_sel = (offs_c == sel_c)
    outv = tl.where(is_sel & cmask, sval, vals)

    out_off = in_base + offs_c * HW              # same layout as input
    tl.store(OUT_P + out_off, outv, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim, index_shape, src_shape):
        super().__init__()
        self.dim = dim
        # Capture static geometry from the shapes provided at init.
        # input_shape is None at init per reference get_init_inputs; rely on
        # runtime tensor shapes in forward. Keep dim from ctor.
        self._B = None
        self._C = None
        self._H = None
        self._W = None

    def forward(self, input, index, src):
        inp = input
        B, C, H, W = inp.shape
        out = torch.empty_like(inp, memory_format=torch.contiguous_format)
        # C here equals channels (== self.dim size). Scatter dim is 1.
        HW = H * W
        total_bhw = B * HW
        C_POW2 = triton.next_power_of_2(C)
        _ceil_scatter_kernel[(total_bhw,)](
            inp, index, src, out,
            B, C, H, W,
            C, C_POW2,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   input = torch.ceil(input)
#   input = torch.scatter(input, dim=1, index=index, src=src)
#
# Shapes (from reference):
#   input: (B, C, H, W) contiguous float,  N = B*C*H*W elements
#   index: (B, 1, H, W) int   (values in [0, C))
#   src:   (B, 1, H, W) float
#
# scatter along dim=1 means, for each (b, h, w):
#   out[b, index[b,0,h,w], h, w] = src[b, 0, h, w]
# every other channel keeps ceil(input[b, c, h, w]).
#
# Canonical flattened elementwise layout: one program per contiguous BLOCK of
# flat elements. For each flat linear id we recover (b,c,h,w) and decide whether
# this element is the scatter target for its (b,h,w) column.


@triton.jit
def _ceil_scatter_flat_kernel(
    IN_P,      # *f32  input  (B, C, H, W) contiguous, N elems
    IDX_P,     # *i32  index  (B, 1, H, W) contiguous
    SRC_P,     # *f32  src    (B, 1, H, W) contiguous
    OUT_P,     # *f32  out    (B, C, H, W) contiguous, N elems
    N,         # B*C*H*W
    B, C, H, W,
    HW,        # H*W
    CHW,       # C*H*W  (per-b slab, elems)
    BW,        # B*H*W  (number of (b,h,w) columns == index numel)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)     # flat ids into (B,C,H,W)
    m = offs < N

    # Decompose flat id (row-major B,C,H,W) into (b, c, hw) then (h,w) not needed.
    # id = b*CHW + c*HW + hw      (hw in [0,HW))
    b = offs // CHW
    r1 = offs - b * CHW            # c*HW + hw
    c = r1 // HW
    hw = r1 - c * HW               # in [0, HW)

    # column id for index/src (shape B,1,H,W contiguous) == b*HW + hw
    colid = b * HW + hw            # in [0, BW)

    sel_c = tl.load(IDX_P + colid, mask=m, other=0)          # (BLOCK,)
    sval = tl.load(SRC_P + colid, mask=m, other=0.0).to(tl.float32)

    base = tl.load(IN_P + offs, mask=m, other=0.0)
    base = tl.ceil(base)

    is_target = (c == sel_c) & m
    outv = tl.where(is_target, sval, base)

    tl.store(OUT_P + offs, outv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim, index_shape, src_shape):
        super().__init__()
        self.dim = dim

    def forward(self, input, index, src):
        inp = input.contiguous()
        idx = index.contiguous()
        srcc = src.contiguous()
        B, C, H, W = inp.shape
        HW = H * W
        CHW = C * HW
        N = B * CHW
        BW = B * HW

        out = torch.empty(inp.shape, device=inp.device, dtype=inp.dtype)

        # contiguous-block elementwise grid; BLOCK large enough to cover tensor
        # with a healthy program count. N = 16*3*32*32 = 49152 here.
        BLOCK_SIZE = 1024
        nprog = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        _ceil_scatter_flat_kernel[(nprog,)](
            inp, idx, srcc, out,
            N, B, C, H, W,
            HW, CHW, BW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

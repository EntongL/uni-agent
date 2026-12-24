import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Adaptive Avg Pool2d + ReLU  (matches torch.nn.AdaptiveAvgPool2d then F.relu)
#
# For output element (oh, ow) the contributing input region is
#   h_start = floor(oh * IH / OH)          h_end = floor((oh+1) * IH / OH)
#   w_start = floor(ow * IW / OW)          w_end = floor((ow+1) * IW / OW)
# out[b, c, oh, ow] = mean( x[b, c, h_start:h_end, w_start:w_end] )
# then ReLU.
#
# One Triton program handles one (b, c, oh, ow) scalar output.  The inner width
# axis of the pool region is vectorised over a masked BLOCK_W tile; the height
# axis is a scalar trip (<= IH/OH rows, small for realistic pool factors).
# ---------------------------------------------------------------------------


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    x_ptr,               # *fp32 [B, C, IH, IW] contiguous
    out_ptr,             # *fp32 [B, C, OH, OW]
    B, C, IH, IW, OH, OW,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes (b, c, oh, ow)  ->  ow fastest
    # out linear index within [B,C,OH,OW]:  ((b*C + c)*OH + oh)*OW + ow
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    bc = tmp // OH          # b*C + c
    c = bc % C
    b = bc // C

    # adaptive boundaries (integer floor divide)
    h_start = (oh * IH) // OH
    h_end = ((oh + 1) * IH) // OH
    w_start = (ow * IW) // OW
    w_end = ((ow + 1) * IW) // OW

    area = (h_end - h_start) * (w_end - w_start)
    area = tl.maximum(area, 1)

    base_in = ((b * C + c) * IH)          # row-block base for this (b,c)

    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    wi_vec = tl.arange(0, BLOCK_W)

    hh = h_start
    while hh < h_end:
        wmask = (wi_vec < (w_end - w_start))
        # absolute w coordinate
        col = w_start + wi_vec
        ptrs = x_ptr + (base_in + hh) * IW + col
        rowv = tl.load(ptrs, mask=wmask, other=0.0)
        acc += rowv
        hh += 1

    s = tl.sum(acc, 0)
    val = s / area.to(x_ptr.dtype.element_ty)
    val = tl.maximum(val, 0.0)            # ReLU

    out_lin = pid                          # same layout mapping as decomposed
    tl.store(out_ptr + out_lin, val)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, IH, IW = x.shape
        OH, OW = self.oh, self.ow

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        # vector tile width >= max pool-region width (IW/OW upper bound = ceil)
        max_wreg = (IW + OW - 1) // OW + 1
        BLOCK_W = triton.next_power_of_2(max(2, max_wreg))

        N = B * C * OH * OW
        # launch one program per output scalar; keep grid sane
        _adaptive_avgpool2d_relu_kernel[(N,)](
            x, out, B, C, IH, IW, OH, OW,
            BLOCK_W=BLOCK_W,
        )
        return out

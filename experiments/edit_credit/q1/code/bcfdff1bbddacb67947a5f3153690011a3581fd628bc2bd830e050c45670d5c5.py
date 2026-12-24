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
# out[b, c, oh, ow] = mean( x[b, c, h_start:h_end, w_start:w_end] )   then ReLU
#
# One Triton program reduces one (b, c, oh, ow) scalar output by loading its
# (<= BH x BW) input pool region as a single masked 2D tile and tl.sum-ing it.
# BH / BW are compile-time power-of-two upper bounds on the region extents.
# ---------------------------------------------------------------------------


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    x_ptr,               # *fp32 [B, C, IH, IW] contiguous
    out_ptr,             # *fp32 [B, C, OH, OW]
    B, C, IH, IW, OH, OW,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes (b, c, oh, ow) with ow fastest; equals the [B,C,OH,OW] linear idx
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    bc = tmp // OH                      # b*C + c
    c = bc % C
    b = bc // C

    # adaptive integer-floor boundaries
    h_start = (oh * IH) // OH
    h_end = ((oh + 1) * IH) // OH
    w_start = (ow * IW) // OW
    w_end = ((ow + 1) * IW) // OW

    rh = tl.arange(0, BH)
    rw = tl.arange(0, BW)
    hmask = rh < (h_end - h_start)
    wmask = rw < (w_end - w_start)
    mask2d = hmask[:, None] & wmask[None, :]

    base_in = ((b * C + c) * IH) * IW          # element offset of row h_start,col0 block origin
    row_off = (h_start + rh)[:, None] * IW
    col_off = (w_start + rw)[None, :]
    ptrs = x_ptr + base_in + row_off + col_off

    tile = tl.load(ptrs, mask=mask2d, other=0.0)
    s = tl.sum(tile, 0)
    s = tl.sum(s, 0)                          # scalar

    area = (h_end - h_start) * (w_end - w_start)
    area = tl.maximum(area, 1)
    val = s / area.to(x_ptr.dtype.element_ty)
    val = tl.maximum(val, 0.0)                # ReLU

    tl.store(out_ptr + pid, val)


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

        # power-of-two upper bounds on a single pool-region extent (ceil division +1)
        reg_h = (IH + OH - 1) // OH
        reg_w = (IW + OW - 1) // OW
        BH = triton.next_power_of_2(reg_h)
        BW = triton.next_power_of_2(reg_w)

        N = B * C * OH * OW
        _adaptive_avgpool2d_relu_kernel[(N,)](
            x, out, B, C, IH, IW, OH, OW,
            BH=BH, BW=BW,
        )
        return out

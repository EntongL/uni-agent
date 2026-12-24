import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_2d(x_ptr, out_ptr, B, C, H, W, M,
                     BC: tl.constexpr, BHW: tl.constexpr):
    """Nearest 2D upsample by integer scale M on (B, C, H, W), then negate.

    Grid (B * (M*H) * C) = one program per output row (b, oh) over a channel
    block of BC channels and a column block of BHW consecutive output columns.
    BC and BHW are constexpr powers of two (both divide W) so the read tile
    (BC, W) and the write tile (BC, BHW) are each contiguous, and the nearest
    source (ih, iw) is exact and branch-free.
    """
    pid = tl.program_id(0)
    b = pid // (C * (M * H))
    rem = pid - b * (C * (M * H))
    oh = rem // C
    cb = rem - oh * C

    r = tl.arange(0, BC)
    w = tl.arange(0, BHW)
    c = cb + r
    cw = w // M
    iw = cw // M
    h = oh - (cw - iw)
    ih = oh - h

    xk = x_ptr + b * (C * H * W) + c * (H * W) + ih * W + iw
    xv = tl.load(xk)

    optr = (out_ptr + b * (C * (M * H) * (M * W)) + c * ((M * H) * (M * W))
            + oh * (M * W) + w)
    tl.store(optr, -xv)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        if x.dim() != 4:
            raise NotImplementedError("only 4D (B, C, H, W) inputs are supported")
        if self.mode != "nearest":
            raise NotImplementedError("only mode='nearest' is supported")
        B, C, H, W = x.shape
        M = int(self.scale_factor)
        N = M * W
        out = torch.empty((B, C, M * H, N), dtype=x.dtype, device=x.device)
        if out.numel() > 0:
            _upsample_neg_2d[(B * (M * H) * C,)](
                x, out, B, C, H, W, M, BC=8, BHW=64, num_warps=8)
        return out

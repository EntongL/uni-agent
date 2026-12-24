import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_2d(x_ptr, out_ptr, B, C, H, W, M,
                     BC: tl.constexpr, BHW: tl.constexpr):
    """Nearest 2D upsample by integer scale M on (B, C, H, W), then negate.

    One program handles one output tile of shape (BC, BHW) taken from a single
    output (b, oh) row, spanning BC channels and BHW output columns.  BC and
    BHW are constexpr powers of two and both divide W, so every read/write is a
    contiguous tile: the input tile (BC, W) and the output tile (BC, BHW).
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

    optr = out_ptr + b * (C * (M * H) * (M * W)) + c * ((M * H) * (M * W)) + oh * (M * W) + w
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

        def _pw2(v):
            p = 1
            while p < v:
                p *= 2
            return p

        BC = _pw2(C)
        BHW = _pw2(N)
        out = torch.empty((B, C, M * H, N), dtype=x.dtype, device=x.device)
        if out.numel() > 0:
            grid = (B * (M * H) * C, )
            _upsample_neg_2d[grid](x, out, B, C, H, W, M,
                                   BC=BC, BHW=BHW, num_warps=8)
        return out

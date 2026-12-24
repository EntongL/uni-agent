import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(X, Y,
                         B, C, H, W,
                         Hout, Wout,
                         Hscale, Wscale,
                         C4, C4W, C4WH,
                         NPROG, BLOCK_SIZE: tl.constexpr):
    p0 = tl.program_id(0)
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < NPROG
    yidx = p0 * BLOCK_SIZE + off
    ymask = mask & (yidx < C4WH)

    # linear y -> (b, c, ho, wo)  row-major
    wo = tl.where(ymask, yidx % Wout, 0)
    tmp = tl.where(ymask, yidx // Wout, 0)
    ho = tl.where(ymask, tmp % Hout, 0)
    tmp2 = tl.where(ymask, tmp // Hout, 0)
    c = tl.where(ymask, tmp2 % C, 0)
    b = tl.where(ymask, tmp2 // C, 0)

    # nearest-neighbor (floor) source indices
    hi = (ho.to(tl.float32) * Hscale).to(tl.int32)
    wi = (wo.to(tl.float32) * Wscale).to(tl.int32)
    hi = tl.minimum(hi, H - 1)
    wi = tl.minimum(wi, W - 1)

    lin = ((b * C4 + c * C4W + hi * C4WH) + wi)
    xval = tl.load(X + lin, mask=ymask)
    tl.store(Y + yidx, -xval, mask=ymask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        sf = self.scale_factor
        Hout = H * sf
        Wout = W * sf
        y = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)

        C4 = C * Hout * Wout
        C4W = Hout * Wout
        C4WH = Wout
        total = B * C4
        Hscale = H / Hout
        Wscale = W / Wout

        BLOCK_SIZE = 1024
        NPROG = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        _upsample_neg_kernel[(NPROG,)](
            x, y,
            B, C, H, W,
            Hout, Wout,
            Hscale, Wscale,
            C4, C4W, C4WH,
            NPROG, BLOCK_SIZE=BLOCK_SIZE,
        )
        return y

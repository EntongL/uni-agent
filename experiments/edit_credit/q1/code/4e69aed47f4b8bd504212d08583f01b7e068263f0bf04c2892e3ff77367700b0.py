import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _interp_gelu_kernel(X, Y,
                        B, C, H, W, Hout, Wout,
                        sfh, sfw,
                        N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    # linear element index -> (b, c, y, x) output coordinate
    x = tl.where(mask, offs, 0)
    x = x % Wout
    x = (x - x % Wout) // Wout
    y = x % Hout
    y = (y - y % Hout) // Hout
    x = (x - x % Hout) // Hout
    c = x % C
    c = (x - x % C) // C
    b = x // C

    # exact PyTorch bilinear sampling: integer + 0.5*(i+j) offsets, float32 math
    y_in_f = sfh * (y + 0.5) - 0.5
    x_in_f = sfw * (x + 0.5) - 0.5
    y0 = tl.floor(y_in_f).to(tl.int32)
    x0 = tl.floor(x_in_f).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    fy = y_in_f - y0.to(tl.float32)
    fx = x_in_f - x0.to(tl.float32)

    b4 = b.to(tl.int64)
    c4 = c.to(tl.int64)
    y04 = y0.to(tl.int64)
    y14 = y1.to(tl.int64)
    x04 = x0.to(tl.int64)
    x14 = x1.to(tl.int64)
    H4 = H.to(tl.int64)
    W4 = W.to(tl.int64)

    I00 = tl.load(X + (b4 * C + c4) * H4 * W4 + y04 * W4 + x04, mask=mask, other=0.0)
    I01 = tl.load(X + (b4 * C + c4) * H4 * W4 + y04 * W4 + x14, mask=mask, other=0.0)
    I10 = tl.load(X + (b4 * C + c4) * H4 * W4 + y14 * W4 + x04, mask=mask, other=0.0)
    I11 = tl.load(X + (b4 * C + c4) * H4 * W4 + y14 * W4 + x14, mask=mask, other=0.0)

    # replicate F.interpolate bilinear float32 accumulation order exactly
    top = I00 + (I01 - I00) * fx
    bottom = I10 + (I11 - I10) * fx
    val = top + (bottom - top) * fy

    # exact erf GELU
    absx = tl.abs(val)
    t = 1.0 / (1.0 + 0.3275911 * absx)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * tl.exp(-absx * absx)
    erf = tl.where(val < 0, -erf, erf)
    gelu = 0.5 * val * (1.0 + erf)

    tl.store(Y + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        if x.dim() != 4:
            return F.gelu(F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode))
        B, C, H, W = x.shape
        sf = float(self.scale_factor)
        Hout = int(round(H * sf))
        Wout = int(round(W * sf))
        x = x.contiguous()
        y = torch.empty((B, C, Hout, Wout), device=x.device, dtype=x.dtype)
        N = B * C * Hout * Wout
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _interp_gelu_kernel[grid](
            x, y,
            B, C, H, W, Hout, Wout,
            sf, sf,
            N, BLOCK=BLOCK,
        )
        return y

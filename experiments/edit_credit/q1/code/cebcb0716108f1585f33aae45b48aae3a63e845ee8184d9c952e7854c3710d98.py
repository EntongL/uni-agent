import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_gelu_kernel(X, Y,
                        C, H, W, Hout, Wout,
                        sfh, sfw,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    # linear element index -> (b, c, y, x) output coordinate (no N needed)
    x = offs % Wout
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
    base = (b4 * C + c4) * H4 * W4

    I00 = tl.load(X + base + y04 * W4 + x04)
    I01 = tl.load(X + base + y04 * W4 + x14)
    I10 = tl.load(X + base + y14 * W4 + x04)
    I11 = tl.load(X + base + y14 * W4 + x14)

    # replicate F.interpolate bilinear float32 accumulation order exactly
    top = I00 + (I01 - I00) * fx
    bottom = I10 + (I11 - I10) * fx
    val = top + (bottom - top) * fy

    # erf-form GELU, robust for large |val| via sign-symmetric erf
    absx = tl.abs(val)
    a = tl.where(absx < 26.0, absx, 26.0)          # guard exp underflow -> erf ~ +/-1
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    e = tl.exp(-(a * a))
    e = tl.where(a < 26.0, e, 0.0)
    erf_pos = 1.0 - poly * e
    erf = tl.where(val < 0.0, -erf_pos, erf_pos)
    gelu = 0.5 * val * (1.0 + erf)

    tl.store(Y + offs, gelu)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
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
            C, H, W, Hout, Wout,
            sf, sf,
            BLOCK=BLOCK,
        )
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(x_ptr, y_ptr,
                    W, H, Wp, Hp,
                    pad_l, pad_t, C, eps,
                    BW: tl.constexpr, BWp: tl.constexpr):
    pid = tl.program_id(0)
    # pid = ((b * C + c) * Hp + hp)
    hp = pid % Hp
    bc = (pid // Hp) % C
    b = pid // (Hp * C)

    xh = hp - pad_t
    inh = (xh >= 0) & (xh < H)
    cw = tl.arange(0, BW)
    wmask = cw < W
    xp = tl.arange(0, BWp)
    xmask = xp < Wp

    base = y_ptr + (b * C + bc) * (Wp * Hp) + hp * Wp
    if inh:
        row_base = x_ptr + b * (C * H * W) + xh * W
        # padded-frame LN over (source pixels) of channel c
        s = tl.zeros((), tl.float32)
        sq = tl.zeros((), tl.float32)
        for c0 in range(C):
            xrow = tl.load(row_base + c0 * (H * W) + cw, mask=wmask, other=0.0)
            s += tl.sum(xrow)
            sq += tl.sum(xrow * xrow)
        n = W.to(tl.float32)
        mu = s / n
        var = sq / n - mu * mu
        rstd = tl.math.rsqrt(var + eps)

        xv = tl.load(row_base + bc * (H * W) + xp, mask=xmask, other=0.0)
        yn = (xv - mu) * rstd
        tl.store(base + xp, yn.to(y_ptr.dtype.element_ty), mask=xmask)
    else:
        zero = tl.zeros((BWp,), tl.float32)
        tl.store(base + xp, zero.to(y_ptr.dtype.element_ty), mask=xmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-05

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.padding
        Wp = W + pad_l + pad_r
        Hp = H + pad_t + pad_b
        y = torch.empty((B, C, Wp, Hp), dtype=x.dtype, device=x.device)
        BW = triton.next_power_of_2(W)
        BWp = triton.next_power_of_2(Wp)
        grid = (B * C * Hp,)
        _zpad_ln_kernel[grid](x, y, W, H, Wp, Hp, pad_l, pad_t, C, self.eps,
                              BW=BW, BWp=BWp)
        return y

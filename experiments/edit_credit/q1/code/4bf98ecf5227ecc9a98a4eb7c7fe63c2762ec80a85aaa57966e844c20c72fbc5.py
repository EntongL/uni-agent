import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(x_ptr, y_ptr,
                    W, H, Wp, Hp,
                    pad_l, pad_t, C, eps,
                    BC: tl.constexpr):
    pid = tl.program_id(0)
    # pid = ((b * C + c) * Hp + hp)
    hp = pid % Hp
    bc = (pid // Hp) % C
    b = pid // (Hp * C)

    xh = hp - pad_t
    inh = (xh >= 0) & (xh < H)
    co = tl.arange(0, BC)
    cmask = co < C
    row_base = x_ptr + b * (C * H * W) + xh * W

    # padded-frame LN over (source pixels) of channel c
    s = tl.zeros((), tl.float32)
    sq = tl.zeros((), tl.float32)
    if inh:
        for xp in range(Wp):
            xv = tl.load(row_base + co * (H * W) + xp, mask=cmask, other=0.0)
            s += tl.sum(xv)
            sq += tl.sum(xv * xv)
    n = W.to(tl.float32)
    mu = s / n
    var = sq / n - mu * mu
    rstd = tl.math.rsqrt(var + eps)

    base = y_ptr + (b * C + bc) * (Wp * Hp) + hp * Wp
    for xp in range(Wp):
        xv = tl.load(row_base + co * (H * W) + xp, mask=cmask, other=0.0)
        yn = (xv - mu) * rstd
        tl.store(base + xp, yn.to(y_ptr.dtype.element_ty), mask=cmask)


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
        BC = triton.next_power_of_2(C)
        grid = (B * C * Hp,)
        _zpad_ln_kernel[grid](x, y, W, H, Wp, Hp, pad_l, pad_t, C, self.eps,
                              BC=BC)
        return y

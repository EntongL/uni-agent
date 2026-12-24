import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, y_ptr,
                 W, H, Wp, Hp,
                 pad_l, pad_t,
                 C,
                 BW: tl.constexpr, BC: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)

    # padded-frame LN mean over full padded image at row h
    co = tl.arange(0, BC)
    cw = tl.arange(0, BW)
    xw = cw - pad_l
    xh = h - pad_t
    inh = (xh >= 0) & (xh < H)
    inw = (xw >= 0) & (xw < W)
    base = x_ptr + b * C * H * W
    vals = tl.load(base + co[None, :] * (H * W)
                   + xh * W
                   + xw[:, None],
                   mask=inw[:, None] & inh & (co[None, :] < C), other=0.0)
    vals = tl.reshape(vals, (BW * BC,))
    mpad = tl.sum(vals) / C
    # original-frame LN mean (source pixels only)
    morig = tl.sum(tl.where(inw, vals, 0.0)) / (W * C)

    if c == 0:
        v = mpad
    elif c == 1:
        v = morig
    else:
        v = 0.0

    yb = y_ptr + (b * C + c) * (Wp * Hp) + h * Wp
    tl.store(yb + tl.arange(0, BW), tl.full((BW,), v, x_ptr.dtype.element_ty))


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
        y = torch.zeros((B, C, Wp, Hp), dtype=x.dtype, device=x.device)
        BC = triton.next_power_of_2(C)
        BW = triton.next_power_of_2(Wp)
        grid = (B, C, Hp)
        _diag_kernel[grid](x, y, W, H, Wp, Hp, pad_l, pad_t, C,
                           BW=BW, BC=BC)
        return y

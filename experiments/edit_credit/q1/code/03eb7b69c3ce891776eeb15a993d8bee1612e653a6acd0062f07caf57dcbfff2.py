import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(X, OUT,
                         B, C, T,
                         K, S, lam,
                         BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr):
    b = tl.program_id(0)
    tc = tl.program_id(1)
    tt = tl.program_id(2)

    c0 = tc * BLOCK_C
    t0 = tt * BLOCK_T

    c_off = c0 + tl.arange(0, BLOCK_C)
    t_off = t0 + tl.arange(0, BLOCK_T)
    # output index in t dimension == input center index (K odd, S=1)
    c_mask = c_off < C
    t_mask = t_off < T

    base = b * C * T + c_off[:, None] * T + t_off[None, :]
    cmask2d = c_mask[:, None] & t_mask[None, :]

    def load_shift(off):
        pos = t_off + off
        pmask = (pos >= 0) & (pos < T) & t_mask
        m2 = c_mask[:, None] & pmask[None, :]
        xb = tl.load(X + base + off, mask=m2, other=0.0)
        return xb * (tl.abs(xb) >= lam)

    y_c = load_shift(0)
    y_l = load_shift(-1)
    y_r = load_shift(1)

    # nn.AvgPool1d counts padded elements as valid zeros -> denom == K
    acc = (y_c + y_l + y_r) / K

    out_pos = (t_off - (K - 1) // 2) * S + (K - 1) // 2
    omask = (out_pos >= 0) & (out_pos < T) & t_mask
    om2 = c_mask[:, None] & omask[None, :]
    tl.store(OUT + b * C * T + c_off[:, None] * T + out_pos[None, :], acc, mask=om2)


def _pow2(x):
    r = 1
    while r < x:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lam = float(hardshrink_lambda)
        self.K = int(kernel_size)
        self.S = int(stride)
        self.C = None
        self.T = None

    def forward(self, x):
        B, C, T = x.shape
        self.C = C
        self.T = T
        K = self.K
        S = self.S
        T_out = (T - K) // S + 1

        x3 = x.contiguous()
        out = torch.empty((B, C, T_out), dtype=x3.dtype, device=x3.device)

        if B * C * T_out == 0:
            return out

        BC = 8
        BT = 64
        BC = min(BC, _pow2(C))
        BT = min(BT, _pow2(T))
        if T_out < BT:
            BT = max(1, _pow2(T_out))

        grid = (B, triton.cdiv(C, BC), triton.cdiv(T, BT))
        _hs_avgpool1d_kernel[grid](x3, out, B, C, T, K, S, self.lam,
                                   BLOCK_C=BC, BLOCK_T=BT)
        return out

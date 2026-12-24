import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _disc_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W,
    Hout, Wout,
    pL, pR, pT, pB,
    eps,
    C_pow2: tl.constexpr,
):
    pid = tl.program_id(0)
    hw = pid % (Hout * Wout)
    n = pid // (Hout * Wout)
    h = hw // Wout
    w = hw % Wout
    in_h = h - pT
    in_w = w - pL
    inside = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    c = tl.arange(0, C_pow2)
    valid_c = c < C
    csel = valid_c & inside
    base_in = n * (C * H * W) + c * (H * W)
    v = tl.load(x_ptr + base_in + in_h * W + in_w, mask=csel, other=0.0)
    wv = tl.load(w_ptr + c, mask=valid_c, other=0.0)
    bv = tl.load(b_ptr + c, mask=valid_c, other=0.0)

    s = tl.sum(v, 0)
    ss = tl.sum(v * v, 0)

    # true-C affine form:  out = (v - s/C)*w + b - (b_c + s/C)*r3
    m3 = s / C
    v3 = ss / C - (s * s) / (C * C)
    r3 = 1.0 / tl.sqrt(v3 + eps)
    T = (v - m3) * wv + bv - (bv + m3) * r3

    # padded-C_pow2 affine form: out = (v - s/Cp)*w + b - (b_c + s/Cp)*r4
    Cp = C_pow2.to(tl.float32)
    m4 = s / Cp
    v4 = ss / Cp - (s * s) / (Cp * Cp)
    r4 = 1.0 / tl.sqrt(v4 + eps)
    P = (v - m4) * wv + bv - (bv + m4) * r4

    base_out = n * (C * Hout * Wout) + c * (Hout * Wout) + h * Wout + w
    tl.store(out_ptr + base_out, tl.where(inside, T, P), mask=valid_c)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.num_channels = num_channels
        self.eps = self.layer_norm.eps

    def forward(self, x):
        N, C, H, W = x.shape
        pL, pR, pT, pB = self.padding.padding
        Hout = H + pT + pB
        Wout = W + pL + pR
        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)
        C_pow2 = triton.next_power_of_2(C)
        _disc_kernel[(N * Hout * Wout,)](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            N, C, H, W, Hout, Wout, pL, pR, pT, pB, self.eps, C_pow2,
        )
        return out

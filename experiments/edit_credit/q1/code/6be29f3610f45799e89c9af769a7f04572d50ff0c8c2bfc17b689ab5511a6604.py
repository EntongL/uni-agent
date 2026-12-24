import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, Y,
    C, n_h_out, n_w_out,
    H_in, W_in,
    K_h, K_w,
    NH, NW,
    BW: tl.constexpr,
    BH: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    h0 = pid_h * BH
    w0 = pid_w * BW

    hh = tl.arange(0, BH)
    ww = tl.arange(0, BW)
    h = h0 + hh[:, None]
    w = w0 + ww[None, :]

    in_mask = (h < n_h_out) & (w < n_w_out)

    h_in = h * K_h
    w_in = w * K_w
    base = (pid_b * C + pid_c) * H_in * W_in + h_in * W_in + w_in  # (BH,BW)

    neg_inf = -float("inf")
    maxv = tl.full((BH, BW), neg_inf, dtype=X.dtype.element_ty)

    for kh in tl.range(K_h):
        for kw in tl.range(K_w):
            vals = tl.load(X + base + (kh * W_in + kw), mask=in_mask, other=neg_inf)
            maxv = tl.maximum(maxv, vals)

    # LeakyReLU default negative_slope=0.01
    x = tl.where(maxv < 0.0, maxv * 0.01, maxv)
    # ELU default alpha=1.0: x>0 -> x ; x<=0 -> exp(x)-1
    out = tl.where(x > 0.0, x, tl.exp(x) - 1.0)

    oidx = (pid_b * C + pid_c) * n_h_out * n_w_out + h * n_w_out + w
    tl.store(Y + oidx, out, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.kh = self.kw = int(kernel_size)
        self.in_channels = int(in_channels)

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        kh, kw = self.kh, self.kw
        n_h_out = (H_in - kh) // kh + 1
        n_w_out = (W_in - kw) // kw + 1
        out = torch.empty((B, C, n_h_out, n_w_out), device=x.device, dtype=x.dtype)

        BW = 16
        BH = max(1, triton.next_power_of_2(n_h_out) // BW)
        BH = min(BH, max(1, n_h_out))

        nw_w = triton.cdiv(n_w_out, BW)
        nw_h = triton.cdiv(n_h_out, BH)
        grid = (B, C, nw_h, nw_w)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, C, n_h_out, n_w_out, H_in, W_in, kh, kw,
            n_h_out, n_w_out, BW=BW, BH=BH,
        )
        return out

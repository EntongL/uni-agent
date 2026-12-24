import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, Y,
    n_c, n_h_out, n_w_out,
    H_in, W_in,
    K_h, K_w,
    NC: tl.constexpr,
    NH: tl.constexpr,
    NW: tl.constexpr,
    N: tl.constexpr,
):
    pid = tl.program_id(0)
    n = tl.arange(0, N)
    c = n // (NH * NW)
    r = n % (NH * NW)
    h = r // NW
    w = r % NW

    h_in = h * K_h
    w_in = w * K_w

    # linear input offset for each output position (shape (N,))
    base = (pid * n_c + c) * H_in * W_in + h_in * W_in + w_in

    kc = c < n_c
    khm = h < n_h_out
    kwm = w < n_w_out
    in_mask = kc & khm & kwm

    neg_inf = -float("inf")
    maxv = tl.full((N,), neg_inf, dtype=X.dtype.element_ty)

    for kh in tl.range(K_h):
        for kw in tl.range(K_w):
            vals = tl.load(X + base + (kh * W_in + kw), mask=in_mask, other=neg_inf)
            maxv = tl.maximum(maxv, vals)

    # LeakyReLU default negative_slope=0.01
    x = tl.where(maxv < 0.0, maxv * 0.01, maxv)

    # ELU default alpha=1.0: x>0 -> x ; x<=0 -> exp(x)-1
    out = tl.where(x > 0.0, x, tl.exp(x) - 1.0)

    oidx = (pid * n_c + c) * n_h_out * n_w_out + h * n_w_out + w
    out_mask = kc & khm & kwm
    tl.store(Y + oidx, out, mask=out_mask)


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

        NC = max(1, triton.next_power_of_2(C))
        NH = max(1, triton.next_power_of_2(n_h_out))
        NW = max(1, triton.next_power_of_2(n_w_out))
        N = NC * NH * NW

        _maxpool_leakyrelu_elu_kernel[(B,)](
            x, out, C, n_h_out, n_w_out, H_in, W_in, kh, kw,
            NC=NC, NH=NH, NW=NW, N=N,
        )
        return out

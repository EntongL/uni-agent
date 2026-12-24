import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_1d(
    x_ptr, out_ptr,
    H, W, B, NH, NW,
    Kh, Kw, d, ph, pw, sh, sw,
    C,
    N: tl.constexpr, PBLK: tl.constexpr,
):
    # one program per (n,i,j); N = C*Kh*Kw elements. Fully 1-D; no 2-D reshape, no cross-dim broadcast.
    pid = tl.program_id(0)
    j = pid % NW
    i = (pid // NW) % NH
    n = (pid // (NW * NH)) % B
    n_in = n * (C * H * W)
    n_out = n * (C * Kh * Kw) * (NH * NW)

    e = tl.arange(0, N)
    cc = e // (Kh * Kw)
    kk = (e // Kw) % Kh
    kw = e % Kw
    in_h = cc * d + kk * d + i * sh - ph
    in_w = kw * d + j * sw - pw
    ok = (cc < C) & (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)
    base_in = n_in + cc * (H * W) + in_h * W + in_w
    vals = tl.load(x_ptr + base_in, mask=ok, other=0.0)
    vals = tl.maximum(vals, 0.0)                       # relu, 1-D

    win_idx = (cc * Kh + kk) * Kw + kw
    base_out = n_out + win_idx * (NH * NW)
    p = tl.arange(0, PBLK)
    tl.store(out_ptr + base_out + p, vals)             # 1-D store: base_out[N] + p[PBLK]


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        d = self.dilation
        ph = pw = self.padding
        sh = sw = self.stride
        NH = (H + 2 * ph - d * (K - 1) - 1) // sh + 1
        NW = (W + 2 * pw - d * (K - 1) - 1) // sw + 1
        P = NH * NW
        out = torch.empty((B, C * K * K, P), dtype=x.dtype, device=x.device)

        def np2(n):
            m = 1
            while m < n:
                m *= 2
            return m

        N = C * K * K
        _relu_unfold_1d[(B * NH * NW,)](
            x, out, H, W, B, NH, NW, K, K, d, ph, pw, sh, sw, C,
            N=np2(N), PBLK=np2(P),
        )
        return out

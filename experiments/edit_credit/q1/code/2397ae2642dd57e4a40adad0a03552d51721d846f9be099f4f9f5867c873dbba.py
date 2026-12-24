import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _c2dsigmin_kernel(X, W, B, OUT,
                      N, C, H, Wd,
                      Oc, K, S, P,
                      HOUT, WOUT,
                      BLOCK_M: tl.constexpr):
    pid0 = tl.program_id(0)
    n = tl.program_id(1)
    m = pid0 * BLOCK_M + tl.arange(0, BLOCK_M)
    h = m // WOUT
    w = m % WOUT
    gh = h * S + P
    gw = w * S + P

    oc = tl.arange(0, Oc)
    kk = tl.arange(0, K * K)
    kc = tl.arange(0, K * K * C)
    oc_b = oc[:, None, None]
    kc_b = kc[None, :, None]
    Wv = tl.load(W + oc_b * (K * K * C) + kc_b)          # [O, KK*C]
    Wv = tl.reshape(Wv, (Oc, K * K, C))

    ov = tl.arange(0, Oc)
    bv = tl.load(B + ov)

    cidx = kc % C
    kkidx = kc // C
    cidx_r = cidx[None, :, None]
    kkidx_r = kkidx[None, :, None]
    hidx = kkidx_r // K
    widx = kkidx_r % K
    base = n * (C * H * Wd) + cidx_r * (H * Wd)
    hpos = gh[None, None, :] - hidx + h[:, None, None]
    wpos = gw[None, None, :] - widx + w[:, None, None]
    hvalid = (hpos >= 0) & (hpos < H)
    wvalid = (wpos >= 0) & (wpos < Wd)
    pv = tl.load(X + base + hpos * Wd + wpos,
                 mask=hvalid & wvalid, other=0.0)
    pv = tl.reshape(pv, (BLOCK_M, K * K, C))

    prod = tl.dot(Wv, tl.permute(pv, (1, 2, 0)))
    prod += bv[:, None]
    prod = tl.sigmoid(prod)
    out_m = tl.min(prod, 0)

    optr = OUT + n * (HOUT * WOUT) + (h * WOUT + w)
    tl.store(optr, out_m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias_shape = bias_shape
        self.register_buffer('weight', torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.register_buffer('bias', torch.randn(bias_shape))

    def forward(self, x):
        N, C, H, Wd = x.shape
        Oc = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        HOUT = (H + 2 * P - K) // S + 1
        WOUT = (Wd + 2 * P - K) // S + 1
        HW = HOUT * WOUT
        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()
        out = torch.empty((N, HOUT, WOUT), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        grid = (HW // BLOCK_M, N)
        _c2dsigmin_kernel[(grid,)](
            x, w, b, out,
            N, C, H, Wd,
            Oc, K, S, P,
            HOUT, WOUT,
            BLOCK_M=BLOCK_M,
        )
        return out

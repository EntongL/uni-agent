import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _c2dsigmin_kernel(X, W, B, OUT,
                      N, C, H, Wd,
                      Oc, K, S, P,
                      HOUT, WOUT,
                      BM: tl.constexpr):
    pid0 = tl.program_id(0)
    n = tl.program_id(1)
    m = pid0 * BM + tl.arange(0, BM)
    hw = m % (HOUT * WOUT)
    h = hw // WOUT
    w = hw % WOUT
    ghp = h * S + P
    gwp = w * S + P
    bnd = 1.0

    for kr in range(0, K):
        for kw in range(0, K):
            hpos = ghp - kr
            wpos = gwp - kw
            xin = tl.load(X + n * (C * H * Wd) + c2 * (H * Wd) + hpos * Wd + wpos)
            xsum = xin + (t2 * 0.0)
            wsum = tl.load(W + c2 * (K * K) + kr * K + kw) + (t2 * 0.0)
            besto = bnd
            for o in range(0, Oc):
                ssum = wsum * xin + (oc2 * 0.0)
                val = tl.sigmoid(tl.sum(ssum, 1) + tl.load(B + o))
                besto = tl.minimum(besto, val)
            outv = tl.minimum(besto, t2 * 0.0)
            bnd = tl.minimum(bnd, outv)

    tl.store(OUT + n * (HOUT * WOUT) + m, bnd)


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
        BM = 32
        grid = (HW // BM, N)
        _c2dsigmin_kernel[(grid,)](
            x, w, b, out,
            N, C, H, Wd,
            Oc, K, S, P,
            HOUT, WOUT,
            BM=BM,
        )
        return out

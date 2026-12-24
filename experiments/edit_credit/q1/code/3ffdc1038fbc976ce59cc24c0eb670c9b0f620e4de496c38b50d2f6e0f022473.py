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

    r16 = tl.arange(0, 16)
    ocM = r16 < Oc
    cM = r16 < C
    krM = r16 < K
    kwM = r16 < K
    oM = r16 < Oc
    oc2 = r16[:, None] * 16 + r16[None, :]
    o2M = oc2 < Oc * Oc

    # weight[o, c, kr, kw] contiguous => off = ((o*K + c)*K + kr)*K + kw
    wo = r16[:, None] * (K * K * C) + r16[None, :] * (K * K)
    wbase = tl.load(W + wo, mask=o2M, other=0.0)          # [16,16] o,c

    acc = tl.full((16, BLOCK_M), 0.0, tl.float32)
    for kr in range(0, K):
        for kw in range(0, K):
            wcM = krM & kwM & ocM & cM
            wcol = tl.load(W + wo + kr * K + kw, mask=o2M & wcM, other=0.0)
            hpos = gh - kr
            wpos = gw - kw
            xmask = (hpos >= 0) & (hpos < H) & (wpos >= 0) & (wpos < Wd)
            for c in range(0, C):
                xm = xmask & (cM[None, :] & (r16[:, None] == c))
                xcol = tl.load(X + n * (C * H * Wd) + c * (H * Wd) + hpos * Wd + wpos,
                               mask=xm, other=0.0)
                prod = wcol * xcol
                srow = tl.sum(tl.where(cM[None, :], prod, 0.0), 1)
                acc += tl.where(ocM[:, None], srow[:, None], 0.0)

    # per-o bias
    bcol = tl.load(B + r16, mask=oM, other=0.0)
    acc += tl.where(oM[:, None], bcol[:, None], 0.0)

    prod = tl.sigmoid(acc)
    prod = tl.where(oM[:, None], prod, float('inf'))
    best = tl.min(prod, 0)

    optr = OUT + n * (HOUT * WOUT) + (h * WOUT + w)
    tl.store(optr, best)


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

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _act_kernel(X, A, BS, Cin, H, W, NH, NW, BLK: tl.constexpr):
    # A[nh,ci,ih,iw] = acos(X)=asin(1-x) ; 2D grid (n,iw)
    pid = tl.program_id(0)
    nh = pid // NW
    nw = pid - nh * NW
    oh = tl.arange(0, BLK)
    iw = nw + oh
    mask = iw < W
    addr = (nh * Cin * H + 0) * W + iw + tl.minimum(oh, 1) * W
    xv = tl.load(X + addr, mask=mask, other=0.0)
    one_minus = 1.0 - tl.minimum(tl.maximum(xv, -1.0), 1.0)
    ax = tl.asin(one_minus)
    tl.store(A + (nh * Cin + 0) * H + tl.minimum(oh, 1) * W + iw, ax, mask=mask)


@triton.jit
def _init_kernel(Bt, Out, BS, Cout, Hout, Wout, BLK: tl.constexpr):
    # zero the whole fp32 output and fold in the bias per (nh,oc) at [0,0]
    pid = tl.program_id(0)
    oc = tl.program_id(1)
    nh = pid // BLK
    rem = pid - nh * BLK
    ow = rem * BLK + tl.arange(0, BLK)
    m = ow < Wout
    addr = nh * Cout * Hout * Wout + oc * Hout * Wout + 0 * Wout + ow
    bias = tl.where(rem == 0, tl.load(Bt + oc), 0.0)
    tl.store(Out + addr, bias, mask=m)


@triton.jit
def _conv_kernel(A, Wt, Out, Cin, Cout, H, W, KH, KW, S, P, Hout, Wout,
                 NW, NWc, NHc, NACC, NB, BLK: tl.constexpr):
    # scatter-accumulate: out[nh,oc,oh,ow] += A[nh,ci,ih,iw]*Wt[ci,oc,kh,kw]
    pid = tl.program_id(0)
    oc = tl.program_id(1)
    ci = tl.program_id(2)
    woff = (ci * Cout + oc) * KH * KW
    for t in tl.range(pid, NACC, NWc * NHc):
        nh = t // NWc
        nw = t - nh * NWc
        oh = tl.arange(0, BLK)
        iw = nw + oh
        base = (nh * Cin + ci) * H * W + iw
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                ih = tl.maximum(oh + P - kh, 0)
                num = ih * S + kw
                val = tl.load(A + base + ih * W + num, mask=num < W, other=0.0)
                val = val + tl.load(Wt + woff + kh * KW + kw)
                tl.atomic_add(Out + nh * Cout * Hout * Wout + oc * Hout * Wout
                              + tl.maximum(oh + P - kh, 0) * Wout
                              + nw * S + kw + (tl.maximum(oh + P - kh, 0) - oh) * S,
                              val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=padding, output_padding=output_padding)
        self._w = None

    def forward(self, x):
        w = self.conv_transpose.weight
        if w is not self._w:
            self._w = w
            self._wv = w.detach().reshape(-1).contiguous()
            self._bv = self.conv_transpose.bias.detach().reshape(-1).contiguous()
        x32 = x.contiguous()
        dev = x32.device
        Cin, Cout, H, W = x32.shape
        KH = KW = self.conv_transpose.kernel_size[0]
        S = self.conv_transpose.stride[0]
        P = self.conv_transpose.padding[0]
        Op = self.conv_transpose.output_padding[0]
        Hout = (H - 1) * S - 2 * P + KH + Op
        Wout = (W - 1) * S - 2 * P + KW + Op
        BS = x32.shape[0]
        A = torch.empty((BS, Cin, H, W), device=dev, dtype=torch.float32)
        wv = self._wv.to(device=dev)
        bv = self._bv.to(device=dev)
        _act_kernel[(BS, W)](x32, A, BS, Cin, H, W, BS, W, BLK=2)
        OUT = torch.empty((BS, Cout, Hout, Wout), device=dev, dtype=torch.float32)
        _init_kernel[(BS * Hout, Cout)](bv, OUT, BS, Cout, Hout, Wout, BLK=32)
        NWc = triton.cdiv(Wout, 32)
        NHc = triton.cdiv(Hout, 32)
        NACC = BS * NHc * NWc
        grid = (triton.cdiv(NACC, Cin * Cout), Cout, Cin)
        _conv_kernel[grid](A, wv, OUT, Cin, Cout, H, W, KH, KW, S, P,
                           Hout, Wout, NWc, NWc, NHc, NACC, 32, BLK=32)
        return OUT.to(x32.dtype)

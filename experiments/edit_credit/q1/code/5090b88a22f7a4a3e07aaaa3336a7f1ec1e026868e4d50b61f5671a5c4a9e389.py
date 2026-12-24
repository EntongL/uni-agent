import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(X, Out, total, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    idx = base + tl.arange(0, BLOCK)
    mask = idx < total
    x = tl.load(X + idx, mask=mask, other=1.0)
    tl.store(Out + idx, tl.log(x), mask=mask)


@triton.jit
def _conv_kernel(X, Wt, Bias, Out,
                 N, H, Wd, OH, OW,
                 IC: tl.constexpr, OC: tl.constexpr,
                 KH: tl.constexpr, KW: tl.constexpr,
                 PH: tl.constexpr, PW: tl.constexpr,
                 BLOCK_IC: tl.constexpr):
    n = tl.program_id(0)
    oc = tl.program_id(1)
    tile = tl.program_id(2)
    npt = tl.num_programs(2)
    total_hw = OH * OW
    hw_per = (total_hw + npt - 1) // npt

    ic = tl.arange(0, BLOCK_IC)
    icm = ic < IC
    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    # weights: Wt[oc, ic, kh, kw]
    wptr = Wt + ((oc * IC + ic) * KH + kh[:, None]) * KW + kw[None, :]
    w = tl.load(wptr, mask=icm[None, :], other=0.0)  # [KH, KW, BLOCK_IC]

    start = tile * hw_per
    end = tl.minimum(start + hw_per, total_hw)
    for hw in range(start, end):
        oh = hw // OW
        ow = hw % OW
        ih = oh - PH + kh
        iw = ow - PW + kw
        m = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)  # [KH,KW]
        ptr = X + ((n * IC + ic) * H + ih[:, None]) * Wd + iw[None, :]
        v = tl.load(ptr, mask=m[:, :, None] & icm[None, None, :], other=0.0)  # [KH,KW,BLOCK_IC]
        acc = tl.sum(v * w, axis=2)  # [KH,KW]
        val = tl.sum(acc)
        b = tl.load(Bias + oc)
        tl.store(Out + ((n * OC + oc) * OH + oh) * OW + ow, val + b)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.IC = in_channels
        self.OC = out_channels
        self.KH, self.KW = kernel_size
        self.stride = stride
        self.PH, self.PW = padding
        self.has_bias = bias
        # Mirror the reference's RNG consumption order: the reference builds
        # its nn.Conv2d (drawing weight/bias from the global RNG) before any
        # inputs are generated.  Draw our weight/bias here, in __init__, so we
        # consume the same number of RNG samples in the same order.
        self._conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, bias=bias)
        self._w = self._conv.weight.detach().clone()
        self._b = (self._conv.bias.detach().clone() if bias
                   else torch.zeros(out_channels))

    def forward(self, x):
        N, IC, H, Wd = x.shape
        OC = self.OC
        OH = (H + 2 * self.PH - self.KH) // self.stride + 1
        OW = (Wd + 2 * self.PW - self.KW) // self.stride + 1

        weight = self._w.to(x.device)
        biasv = self._b.to(x.device)

        xlog = torch.empty_like(x)
        total = N * IC * H * Wd
        BLOCK = 4096
        _log_kernel[(total // BLOCK,)](x, xlog, total, BLOCK=BLOCK)

        out = torch.empty(N, OC, OH, OW, device=x.device, dtype=xlog.dtype)
        npt = 4
        grid = (N, OC, npt)
        _conv_kernel[grid](xlog, weight, biasv, out,
                           N, H, Wd, OH, OW,
                           IC=IC, OC=OC,
                           KH=self.KH, KW=self.KW,
                           PH=self.PH, PW=self.PW,
                           BLOCK_IC=4)
        return out

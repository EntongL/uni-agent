import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_fwd(X, W, BIAS, C,
                Cin: tl.constexpr, Cout: tl.constexpr, Wlen, L, P: tl.constexpr,
                K: tl.constexpr, KP: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr,
                ROW_IS_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_cb = tl.program_id(1)
    pid_b = tl.program_id(2)
    b = pid_b
    c0 = pid_cb * BC
    offs_w = pid_m * BM + tl.arange(0, BM)
    offs_c = c0 + tl.arange(0, BC)
    offs_k = tl.arange(0, KP)
    mmask = offs_w < Wlen
    kmask = offs_k < K
    cmask = offs_c < Cin
    kmask2 = kmask[None, :]
    cmask2 = cmask[None, :]
    cmask3 = cmask[None, None, :]
    mm = mmask[:, None]
    acc = tl.zeros((BM, BC), dtype=X.dtype.element_ty)
    for kb in range(0, KP, K):
        offs_kb = kb + offs_k
        if ROW_IS_C:
            x = tl.load(X + (b * Cout + offs_c[None, :]) * L + (offs_w[:, None] - P + offs_kb[None, :]),
                        mask=(mm & (offs_w[:, None] - P + offs_kb[None, :] >= 0)
                              & (offs_w[:, None] - P + offs_kb[None, :] < L)
                              & cmask2 & kmask2), other=0.0)
        else:
            x = tl.load(X + (b * Wlen + offs_w[:, None]) * Cin + offs_c[None, :]
                        + (offs_kb[None, :] - P),
                        mask=(mm & (offs_w[:, None] - P + offs_kb[None, :] >= 0)
                              & (offs_w[:, None] - P + offs_kb[None, :] < L)
                              & cmask2 & kmask2), other=0.0)
        w = tl.load(W + offs_c[None, :] * K + offs_kb[None, :], mask=kmask2, other=0.0)
        acc += x * w
    outc = c0 + tl.arange(0, BC)
    bias = tl.load(BIAS + outc, mask=outc < Cout, other=0.0)
    acc += bias[None, :]
    omask = outc < Cout
    tl.store(C + (b * Cout + outc[None, :]) * L + offs_w[:, None], acc,
             mask=mm & (omask[None, :]))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self._w1 = self.transpose.weight.detach()
        self._b1 = self.transpose.bias.detach()
        self._w2 = self.conv1d.weight.detach()
        self._b2 = self.conv1d.bias.detach()
        self._init = False

    def _conv(self, X, W, B, Cin, Cout, K, Wlen, L, P, dev, dt, row_is_c):
        KP = 8
        BM, BC = 32, 32
        C = torch.empty((X.size(0), Cout, L), device=dev, dtype=dt)
        _conv1d_fwd[(triton.cdiv(Wlen, BM), triton.cdiv(Cin, BC), X.size(0))](
            X, W, B, C, Cin=Cin, Cout=Cout, Wlen=Wlen, L=L, P=P, K=K, KP=KP,
            BM=BM, BC=BC, ROW_IS_C=row_is_c)
        return C

    def forward(self, x):
        if not self._init:
            dev = x.device
            self._w1 = self._w1.to(dev)
            self._b1 = self._b1.to(dev)
            self._w2 = self._w2.to(dev)
            self._b2 = self._b2.to(dev)
            self._init = True
        K = self.kernel_size
        P = self.padding
        Cin = self.in_channels
        Cout = self.out_channels
        Wlen = x.size(-1)
        L = Wlen
        x1 = self._conv(x, self._w1, self._b1, Cin, Cout, K, Wlen, L, P, x.device, x.dtype, False)
        x2 = self._conv(x1, self._w2, self._b2, Cout, Cout, K, Wlen, L, P, x.device, x.dtype, True)
        return x2.permute(0, 2, 1)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1(X, A,
            Cin: tl.constexpr, Cout, Wlen, L, P: tl.constexpr, K: tl.constexpr,
            KP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ROW_IS_C: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_b = tl.program_id(2)
    n = pid_n
    offs_m = pid_m * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, KP)
    offs_c = tl.arange(0, Cin)
    mmask = offs_m < Wlen
    kmask = offs_k < K
    msk = (mmask[:, None] & (offs_m[:, None] - P >= 0)
           & (offs_m[:, None] - P < L)) & kmask[None, :]
    if ROW_IS_C:
        base = (pid_b * L + n) * Wlen + (offs_m[:, None] - P)
        Xv = tl.load(X + base, mask=mmask[:, None], other=0.0)
    else:
        base = (pid_b * Wlen + offs_m[:, None]) * Cin + n
        Xv = tl.load(X + base, mask=mmask[:, None], other=0.0)
    acc = tl.sum(Xv[:, :, None] * (offs_k[None, None, :] < K), 1)  # (BN,Cin)
    tl.store(A + (pid_b * Cout + n) * L * Cin + offs_m[:, None] * Cin + offs_c[None, :],
             acc, mask=mmask[:, None])


@triton.jit
def _stage2(A, W, BIAS, C,
            Cin: tl.constexpr, Cout, Wlen, L, P: tl.constexpr, K: tl.constexpr,
            KP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_b = tl.program_id(2)
    n = pid_n
    offs_m = pid_m * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, KP)
    offs_c = tl.arange(0, Cin)
    mmask = offs_m < Wlen
    msk = (mmask[:, None] & (offs_m[:, None] - P >= 0)
           & (offs_m[:, None] - P < L)) & (offs_k[None, :] < K)
    Abase = (pid_b * Cout + n) * L * Cin
    Av = tl.load(A + Abase + (offs_m[:, None] - P) * Cin + offs_c[None, :],
                 mask=mmask[:, None], other=0.0)
    wk = tl.load(W + n * Cin * K + offs_k[:, None] * Cin + offs_c[None, :])
    t = tl.sum(Av[:, :, None] * wk[None, :, :], 2)  # (BN,KP)
    acc = tl.sum(t * msk, 1)  # (BN,)
    acc += tl.load(BIAS + n)
    tl.store(C + (pid_b * Cout + n) * L + offs_m, acc, mask=mmask)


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
        BN = 64
        B = X.size(0)
        A = torch.empty((B, Cout, L, Cin), device=dev, dtype=dt)
        _stage1[(Cout, triton.cdiv(Wlen, BN), B)](
            X, A, Cin=Cin, Cout=Cout, Wlen=Wlen, L=L, P=P, K=K, KP=KP,
            BN=BN, BK=KP, ROW_IS_C=row_is_c)
        C = torch.empty((B, Cout, L), device=dev, dtype=dt)
        _stage2[(Cout, triton.cdiv(Wlen, BN), B)](
            A, W, B, C, Cin=Cin, Cout=Cout, Wlen=Wlen, L=L, P=P, K=K, KP=KP,
            BN=BN, BK=KP)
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

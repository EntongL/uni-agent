import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _im2col(X, A,
            Cin: tl.constexpr, Cout, Wlen, L, P: tl.constexpr, K: tl.constexpr,
            KP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, ROW_IS_C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_b = tl.program_id(2)
    m0 = pid_m * BM
    k0 = pid_k * BK
    offs_m = m0 + tl.arange(0, BM)
    offs_k = k0 + tl.arange(0, BK)
    offs_c = tl.arange(0, Cin)
    mmask = offs_m < Wlen
    msk = (mmask[:, None] & (offs_m[:, None] - P >= 0)
           & (offs_m[:, None] - P < L))
    if ROW_IS_C:
        base = (pid_b * L + offs_c[None, None, :]) * Wlen + (offs_m[:, None, None] - P)
    else:
        base = (pid_b * Wlen + offs_m[:, None, None]) * Cin + offs_c[None, None, :]
        base = base * L + (offs_m[:, None, None] - P)
    v = tl.load(X + base, mask=msk[:, :, None], other=0.0)
    tl.store(A + ((pid_b * (2 * Wlen) + offs_m[:, None, None]) * Cin
                  + offs_c[None, None, :]) * KP + offs_k[None, :, None], v)


@triton.jit
def _conv_gemm(A, W, BIAS, C,
               Cout: tl.constexpr, Cin: tl.constexpr, KP: tl.constexpr,
               Wlen, L, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for k0 in range(0, KP, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(A + ((pid_b * (2 * Wlen) + offs_m[:, None]) * Cin
                         + offs_k[None, :]) * KP)
        w = tl.load(W + offs_n[None, :] * Cin + offs_k[:, None])
        acc = tl.dot(a, w, acc)
    bias = tl.load(BIAS + offs_n)
    acc += bias[None, :]
    mmask = offs_m < L
    tl.store(C + (pid_b * Cout + offs_n[None, :]) * L + offs_m[:, None], acc,
             mask=mmask[:, None])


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
        KP = 16
        BK = 16
        BM, BN = 32, 32
        A = torch.zeros((X.size(0), 2 * Wlen, Cin, KP), device=dev, dtype=dt)
        _im2col[(triton.cdiv(Wlen, BM), triton.cdiv(KP, BK), X.size(0))](
            X, A, Cin=Cin, Cout=Cout, Wlen=Wlen, L=L, P=P, K=K, KP=KP, BM=BM, BK=BK,
            ROW_IS_C=row_is_c)
        C = torch.empty((X.size(0), Cout, L), device=dev, dtype=dt)
        _conv_gemm[(triton.cdiv(Wlen, BM), triton.cdiv(Cout, BN), X.size(0))](
            A, W, B, C, Cout=Cout, Cin=Cin, KP=KP, Wlen=Wlen, L=L, BM=BM, BN=BN, BK=BK)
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

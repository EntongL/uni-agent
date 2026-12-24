import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _im2col(X, A,
            Cin: tl.constexpr, Cout, Wlen, L, P: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_k = tl.program_id(2)
    pid_b = tl.program_id(3)
    m0 = pid_m * BM
    c0 = pid_c * BN
    k0 = pid_k * BK
    offs_m = m0 + tl.arange(0, BM)
    offs_c = c0 + tl.arange(0, BN)
    offs_k = k0 + tl.arange(0, BK)
    mmask = offs_m < Wlen
    cmask = offs_c < Cout
    kmask = offs_k < K
    src = (offs_m[:, None, None] - P) + offs_k[None, None, :]
    msk = (mmask[:, None, None] & (src >= 0) & (src < L)) \
        & (cmask[None, :, None]) & (kmask[None, None, :])
    v = tl.load(X + ((pid_b * Cin + offs_c[None, :, None]) * L + src),
                mask=msk, other=0.0)
    # A[b, n, c, k] = v ; n<2*Wlen, c<Cout, k<K (all in-bounds, unmasked store)
    tl.store(A + (((pid_b * (2 * Wlen) + offs_m[:, None, None]) * Cout
                   + offs_c[None, :, None]) * K + offs_k[None, None, :]), v)


@triton.jit
def _conv_gemm(A, W, BIAS, C,
               Wlen, L, Cout: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(K // BK):
        a = tl.load(A + ((pid_b * (2 * Wlen) + offs_m[:, None]) * Cout + offs_n[None, :]) * K
                    + offs_k[:, None])
        w = tl.load(W + (offs_n[:, None] * Cout + offs_k[None, :]))
        acc = tl.dot(tl.trans(a), w, acc)
    bias = tl.load(BIAS + offs_n)
    acc += bias[None, :]
    tl.store(C + (pid_b * Cout + offs_n[:, None]) * L + offs_m[None, :], tl.trans(acc))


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

    def _conv(self, X, W, B, Cin, Cout, K, Wlen, L, P, dev, dt):
        BM, BN, BK = 32, 32, 4
        A = torch.empty((X.size(0), 2 * Wlen, Cout, K), device=dev, dtype=dt)
        _im2col[(triton.cdiv(Wlen, BM), triton.cdiv(Cout, BN), K // BK, X.size(0))](
            X, A, Cin=Cin, Cout=Cout, Wlen=Wlen, L=L, P=P, K=K, BM=BM, BN=BN, BK=BK)
        C = torch.empty((X.size(0), Cout, L), device=dev, dtype=dt)
        _conv_gemm[(triton.cdiv(Wlen, BM), triton.cdiv(Cout, BN), X.size(0))](
            A, W, B, C, Wlen=Wlen, L=L, Cout=Cout, K=K, BM=BM, BN=BN, BK=BK)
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
        x1 = self._conv(x, self._w1, self._b1, Cin, Cout, K, Wlen, L, P, x.device, x.dtype)
        x1 = x1.permute(0, 2, 1).contiguous()  # (B,Wlen,Cout)
        x2 = self._conv(x1, self._w2, self._b2, Cout, Cout, K, Wlen, L, P, x.device, x.dtype)
        return x2.permute(0, 2, 1)

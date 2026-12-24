import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(X1p, X2p, Op, D: tl.constexpr, BLOCK_D: tl.constexpr):
    """out[b] = dot(x1[b], x2[b]) / (||x1[b]|| * ||x2[b]||); reduction fully in-register."""
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    x1 = tl.load(X1p + b * D + offs)
    x2 = tl.load(X2p + b * D + offs)
    nrm1 = tl.sqrt(tl.sum(x1 * x1))
    nrm2 = tl.sqrt(tl.sum(x2 * x2))
    out = tl.sum(x1 * x2) / (nrm1 * nrm2)
    tl.store(Op + b, out.to(X1p.dtype.element_ty))


@triton.jit
def _mmlayernorm(Xp, WP, BP, Yp, M, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    """y[b] = LN( x[b] @ W^T + b ) ; x(M,K) fp32, W(N,K), b(N), y(M,N). 1 program/row, fp32."""
    b = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BK)
    xb = tl.load(Xp + b * K + offs_k)
    acc = tl.zeros((N,), tl.float32)
    for k0 in range(0, K, BK):
        Wt = tl.load(WP + offs_n[:, None] * K + k0 + offs_k[None, :])
        acc += tl.sum(Wt * xb[None, :], axis=1)
    bias = tl.load(BP + offs_n)
    z = acc + bias
    mu = tl.sum(z) / N
    v = tl.sum((z - mu) * (z - mu)) / N
    y = (z - mu) * tl.rsqrt(v + 1e-5)
    tl.store(Yp + b * N + offs_n, y)


@triton.jit
def _relu_kernel(Yp, N: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, N)
    z = tl.load(Yp + b * N + offs)
    tl.store(Yp + b * N + offs, tl.maximum(z, 0.0))


def _init_params(K, N):
    # W[n,k] = randn(N,K) * K**(-0.5); b[n] = randn(N) * K**(-0.5).
    W = (torch.randn(N, K, device="cpu", dtype=torch.float32) * (K ** -0.5)).contiguous()
    B = (torch.randn(N, K ** -0.5, device="cpu", dtype=torch.float32) * (K ** -0.5)).contiguous()
    return W, B


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.K = int(input_shape[1])
        self.D = int(output_size)
        self.L1N = 256
        self.L2N = 128
        self.W1, self.B1 = _init_params(self.K, self.L1N)
        self.W2, self.B2 = _init_params(self.L1N, self.L2N)
        self.W3, self.B3 = _init_params(self.L2N, self.D)

    def forward(self, x1, x2):
        x1 = x1.contiguous().to(torch.float32)
        x2 = x2.contiguous().to(torch.float32)
        B, K = x1.shape
        W1, B1 = self.W1.to(x1.device), self.B1.to(x1.device)
        W2, B2 = self.W2.to(x1.device), self.B2.to(x1.device)
        W3, B3 = self.W3.to(x1.device), self.B3.to(x1.device)
        z1 = torch.empty(B, self.L1N, device=x1.device, dtype=torch.float32)
        _mmlayernorm[(B,)](x1, W1, B1, z1, B, N=self.L1N, K=K, BK=32)
        _relu_kernel[(B,)](z1, N=self.L1N)
        z2 = torch.empty(B, self.L2N, device=x1.device, dtype=torch.float32)
        _mmlayernorm[(B,)](z1, W2, B2, z2, B, N=self.L2N, K=self.L1N, BK=32)
        _relu_kernel[(B,)](z2, N=self.L2N)
        y1 = torch.empty(B, self.D, device=x1.device, dtype=torch.float32)
        _mmlayernorm[(B,)](z2, W3, B3, y1, B, N=self.D, K=self.L2N, BK=32)
        z1 = torch.empty(B, self.L1N, device=x2.device, dtype=torch.float32)
        _mmlayernorm[(B,)](x2, W1, B1, z1, B, N=self.L1N, K=K, BK=32)
        _relu_kernel[(B,)](z1, N=self.L1N)
        z2 = torch.empty(B, self.L2N, device=x2.device, dtype=torch.float32)
        _mmlayernorm[(B,)](z1, W2, B2, z2, B, N=self.L2N, K=self.L1N, BK=32)
        _relu_kernel[(B,)](z2, N=self.L2N)
        y2 = torch.empty(B, self.D, device=x2.device, dtype=torch.float32)
        _mmlayernorm[(B,)](z2, W3, B3, y2, B, N=self.D, K=self.L2N, BK=32)
        out = torch.empty(B, device=x1.device, dtype=torch.float32)
        _cosine_kernel[(B,)](y1, y2, out, D=self.D, BLOCK_D=16)
        return out

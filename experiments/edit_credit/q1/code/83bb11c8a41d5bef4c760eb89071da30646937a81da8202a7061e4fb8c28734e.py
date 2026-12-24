import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    m_mask = offs_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # W is [N, K] row-major; we need W[n, k]
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=(offs_k < K)[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))
    b = tl.load(B + offs_n).to(tl.float32)
    acc += b[None, :]
    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :],
             acc.to(OUT.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _sigmoid_kernel(X, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.sigmoid(x)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _sigmoid_prod_kernel(X, OUT, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK + tl.arange(0, BLOCK)
    m_mask = offs_m < M
    acc = tl.full((BLOCK,), 1.0, dtype=tl.float32)
    for n0 in range(0, N, BLOCK):
        offs_n = n0 + tl.arange(0, BLOCK)
        n_mask = (offs_n < N)[None, :]
        x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                    mask=m_mask[:, None] & n_mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(x)
        s = tl.where((offs_n < N)[None, :], s, 1.0)
        acc = acc * tl.exp(tl.sum(tl.log(s + 1e-38), axis=1))
    tl.store(OUT + offs_m, acc, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def _linear(self, x, w, b):
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 32
        BK = 32
        grid = ((M + BM - 1) // BM,)
        _linear_kernel[grid](x, w, b, out, M, N, K,
                             BM=BM, BN=BN, BK=BK, num_warps=4)
        return out

    def _sigmoid(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _sigmoid_kernel[grid](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out

    def forward(self, x):
        h = self._linear(x, self.fc1.weight, self.fc1.bias)
        h = self._sigmoid(h)
        y = self._linear(h, self.fc2.weight, self.fc2.bias)
        M = y.shape[0]
        N = y.shape[1]
        out = torch.empty((M,), device=y.device, dtype=y.dtype)
        BLOCK = 32
        grid = ((M + BLOCK - 1) // BLOCK,)
        _sigmoid_prod_kernel[grid](y, out, M, N, BLOCK=BLOCK, num_warps=4)
        return out

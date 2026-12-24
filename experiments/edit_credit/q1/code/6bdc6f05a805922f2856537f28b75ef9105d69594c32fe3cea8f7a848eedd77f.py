import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, OUT,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = sum_k logical_or(x[m,k]>0, x[m,k]<1) * W[n,k] + B[n]
    # Single program, full (M,N) output. Only tl.arange / tl.dot / tl.load / tl.store.
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for m0 in range(0, M, BM):
        for n0 in range(0, N, BN):
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, K, BK):
                x = tl.load(X + (m0 + offs_m)[:, None] * K + (k0 + offs_k)[None, :],
                            mask=(m0 + offs_m)[:, None] < M, other=0.0)
                m = ((x > 0) | (x < 1)).to(tl.float32)
                w = tl.load(W + (n0 + offs_n)[:, None] * K + (k0 + offs_k)[None, :],
                            mask=(n0 + offs_n)[:, None] < N, other=0.0)
                acc += tl.dot(m, tl.trans(w))

            bias = tl.load(B + (n0 + offs_n), mask=(n0 + offs_n) < N, other=0.0)
            acc += bias[None, :]

            tl.store(OUT + (m0 + offs_m)[:, None] * N + (n0 + offs_n)[None, :], acc,
                     mask=((m0 + offs_m) < M)[:, None] & ((n0 + offs_n) < N)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M, K = x2d.shape
        N = self.linear.out_features
        W = self.linear.weight
        b = self.linear.bias

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        _fused_kernel[(1,)](x2d, W, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out.reshape(orig_shape[:-1] + (N,))

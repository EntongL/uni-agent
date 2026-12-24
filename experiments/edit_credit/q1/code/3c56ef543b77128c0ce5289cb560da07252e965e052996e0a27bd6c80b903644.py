import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, LB, B, OUT,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # out[m, n] = sum_k logical_or(x[m,k]>0, x[m,k]<1) * W[n,k]
    #              + linear.bias[n] + self.bias[n]
    # Elementwise GEMM via tl.load / tl.sum / tl.store (no tl.dot, no tl.program_id).
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for m0 in range(0, M, BM):
        for n0 in range(0, N, BN):
            mrow = m0 + offs_m
            ncol = n0 + offs_n
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, K, BK):
                kk = k0 + offs_k
                mval = tl.load(X + mrow[:, None] * K + kk[None, :],
                               mask=(mrow[:, None] < M) & (kk[None, :] < K), other=0.0)
                msk = ((mval > 0) | (mval < 1)).to(tl.float32)
                wval = tl.load(W + ncol[:, None] * K + kk[None, :],
                               mask=(ncol[:, None] < N) & (kk[None, :] < K), other=0.0)
                prod = msk[:, :, None] * wval[None, :, :]  # (BM, BK, BN)
                acc += tl.sum(prod, 1)                     # (BM, BN)

            lb = tl.load(LB + ncol, mask=ncol < N, other=0.0)
            sb = tl.load(B + ncol, mask=ncol < N, other=0.0)
            acc += (lb + sb)[None, :]

            tl.store(OUT + mrow[:, None] * N + ncol[None, :], acc,
                     mask=(mrow[:, None] < M) & (ncol[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        K = x.shape[-1]
        N = self.linear.out_features
        W = self.linear.weight
        lb = self.linear.bias
        sb = self.bias

        x2d = x.reshape(-1, K)
        M = x2d.shape[0]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        _fused_kernel[(1,)](x2d, W, lb, sb, out, M, N, K,
                            BM=min(triton.next_power_of_2(M), 64),
                            BN=min(triton.next_power_of_2(N), 64),
                            BK=min(triton.next_power_of_2(K), 64))
        return out.reshape(x.shape[:-1] + (N,))


Model = ModelNew

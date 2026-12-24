import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W, B, OUT,
                  M, N, K,
                  BM: tl.constexpr, BK: tl.constexpr):
    # Fused: mask = logical_or(x>0, x<1) ; out = mask @ W.T + b
    # Uses only tl.arange / tl.sum / tl.dot (no tl.program_id).
    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BK)

    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(X + offs_m[:, None] * K + (k0 + offs_k)[None, :],
                    mask=offs_m[:, None] < M, other=0.0)
        m = ((x > 0) | (x < 1)).to(tl.float32)
        w = tl.load(W + offs_n[:, None] * K + (k0 + offs_k)[None, :],
                    mask=offs_n[:, None] < N, other=0.0)
        acc += tl.dot(m, tl.trans(w))

    bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
    acc += bias[None, :]

    out = tl.sum(acc, 0)  # (BK,)
    tl.store(OUT + offs_n, out, mask=offs_n < N)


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
        BK = min(triton.next_power_of_2(N), 64)
        out = torch.empty((N,), dtype=torch.float32, device=x.device)
        _fused_kernel[(1,)](x2d, W, b, out, M, N, K, BM=BM, BK=BK)
        return out.reshape(orig_shape[:-1] + (N,))

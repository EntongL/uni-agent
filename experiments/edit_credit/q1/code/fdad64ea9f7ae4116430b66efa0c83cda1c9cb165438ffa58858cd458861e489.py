import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (identical to torch.nn.functional.selu / torch.special)
ALPHA: tl.constexpr = 1.6732632423543772848170429916717
SCALE: tl.constexpr = 1.0507009873554804934193349852946
LOG2E: tl.constexpr = 1.4426950408889634073599246810019


@triton.jit
def _selu_linear_rowmean_kernel(X, W, B, OUT,
                                N: tl.constexpr, K: tl.constexpr,
                                BK: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, N)
    kmask = tl.arange(0, BK) < K

    # Linear: y[r, n] = sum_k x[r, k] * W[n, k]  (+ bias)
    acc = tl.zeros((N,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        xv = tl.load(X + row * K + k, mask=kmask, other=0.0).to(tl.float32)
        wv = tl.load(W + offs_n[:, None] * K + k[None, :],
                     mask=kmask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(xv[None, :] * wv, axis=1)

    bias = tl.load(B + offs_n).to(tl.float32)
    acc = acc + bias

    # SELU(z) = scale * z (z>0) else alpha * (exp(z) - 1)
    ez = tl.exp2(acc * LOG2E)
    y = tl.where(acc > 0, SCALE * acc, ALPHA * (ez - 1.0))

    # Row mean over the out_features dimension
    m = tl.sum(y) / N
    tl.store(OUT + row, m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M, K = x.shape
        N = w.shape[0]

        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BK = triton.next_power_of_2(K)
        _selu_linear_rowmean_kernel[(M,)](
            x, w, b, out, N=N, K=K, BK=BK)
        return out

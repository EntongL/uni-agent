import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_hardshrink_kernel(
    X, W, Out,
    M, N,
    K: tl.constexpr,
):
    # X: (M, K) row-major
    # W: (N, K) row-major  (nn.Linear weight)
    # result[i] = diag(X @ W.T)[i] = dot(X[i, :], W[i, :]) for i in [0, out_len)
    i = tl.program_id(0)
    if i >= M or i >= N:
        return
    k = tl.arange(0, K)
    x = tl.load(X + i * K + k)
    w = tl.load(W + i * K + k)
    val = tl.sum(x * w)
    val = tl.where(tl.abs(val) > 0.5, val, 0.0)
    tl.store(Out + i, val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        M = x.shape[0]
        K = self.linear.in_features
        N = self.linear.out_features
        out_len = M if M < N else N
        out = torch.empty(out_len, dtype=x.dtype, device=x.device)
        grid = (out_len,)
        _diag_hardshrink_kernel[grid](
            x, self.linear.weight, out, M, N, K=K,
        )
        return out

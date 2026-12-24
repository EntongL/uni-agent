import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    X, W, B, Y,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.dot(x, tl.trans(w))
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n)
    acc += b[None, :]

    # elu: x if x>0 else exp(x)-1
    e = tl.exp(acc) - 1.0
    elu = tl.where(acc > 0, acc, e)
    # hardshrink (lambda=0.5)
    out = tl.where(tl.abs(elu) > 0.5, elu, 0.0)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        K = self.in_features
        N = self.out_features
        M = x.shape[0]

        x = x.contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 16
        BK = 32

        grid = (M // BM, N // BN)
        _linear_elu_hardshrink_kernel[grid](
            x, w, b, y, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y

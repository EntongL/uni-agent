import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_clamp_softplus(X, W, Bias, Y,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # X is (M, K) row-major; W is the nn.Linear weight (N, K) row-major.
    # GEMM tile: out[m, n] = sum_k X[m, k] * W[n, k]  ->  tl.dot(x, w^T)
    x_ptrs = X + rm[:, None] * K + rk[None, :]
    w_ptrs = W + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(Bias + rn)
    acc += b[None, :]

    # reference: torch.maximum(linear, 0) == relu, then Softplus = log(1 + exp(.))
    z = tl.maximum(acc, 0.0)
    y = tl.log(1.0 + tl.exp(z))

    y_ptrs = Y + rm[:, None] * N + rn[None, :]
    tl.store(y_ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        self.linear1 = nn.Linear(in_features, self.out_features)
        self.softplus = nn.Softplus()

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        grid = (M // BM, N // BN)
        _lin_clamp_softplus[grid](
            x, self.linear1.weight, self.linear1.bias, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(X, W, B, Y,
                              M,
                              N, K,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # y[m,n] = expm1( silu( x[m,:] . W[n,:] + B[n] ) )   (Linear: W is (out,in))
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n).to(acc.dtype)
    z = acc + bias[None, :]

    silu = z * tl.sigmoid(z)
    y = tl.exp(silu) - 1.0

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(in_features, dtype=self.linear.weight.dtype))
            self.linear.bias.zero_()

    def forward(self, x):
        N = self.in_features
        K = self.in_features
        M = x.shape[0]
        x = x.contiguous()
        W = self.linear.weight
        b = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_linear_expm1_kernel[grid](
            x, W, b, y, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return y

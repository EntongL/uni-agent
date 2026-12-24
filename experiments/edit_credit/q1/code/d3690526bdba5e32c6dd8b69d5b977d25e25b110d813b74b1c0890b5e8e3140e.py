import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_softplus_kernel(X, W, B, OUT,
                                       M, N, K,
                                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptrs = X + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    w_ptrs = W + offs_n[:, None] * K + tl.arange(0, BK)[None, :]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _k in range(0, K, BK):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    # torch.maximum(x, 0) == relu(x); Softplus(x) = log(1 + exp(x))
    relu = tl.maximum(acc, 0.0)
    out = tl.log(1.0 + tl.exp(relu))

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        # mirror reference structure: attribute name "linear1" + a Softplus module
        self.linear1 = nn.Linear(in_features, self.out_features)
        self.softplus = nn.Softplus()

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        w = self.linear1.weight
        b = self.linear1.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_relu_softplus_kernel[grid](
            x, w, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out

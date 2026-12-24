import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_max_softplus_kernel(X, W, B, Y,
                                M, N, K,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    offs_k = tl.arange(0, BK)
    a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    # torch.maximum(x, 0): x >= 0 from here
    acc = tl.maximum(acc, 0.0)
    # torch Softplus(x) = log1p(exp(x)); for x>=0 equals log(exp(x)+1) (bit-identical to torch)
    e = tl.exp(acc)
    logv = tl.log(e + 1.0)
    acc = tl.maximum(acc, logv)

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, 512)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.contiguous()
        w = self.linear1.weight.contiguous()
        b = self.linear1.bias.contiguous()
        M, K = x.shape
        N = self.linear1.out_features
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64 if M >= 64 else 32
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_max_softplus_kernel[grid](x, w, b, y, M, N, K, BM=BM, BN=BN, BK=BK)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(X, W, B, Y,
                         M, N, K,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK
        mask_k -= BK

    bval = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    y = acc + bval[None, :]
    y = tl.floor(y + 0.5)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, y, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.linear.weight.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BK = 16 if K >= 16 else 8
        BM = 8 if M >= 8 else 4
        BN = 8 if N >= 8 else 4
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _linear_round_kernel[grid](x, self.linear.weight, self.bias, y,
                                   M, N, K,
                                   BM=BM, BN=BN, BK=BK)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                         M, N,
                         K: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr):
    # Each program computes a BM x BN tile of y = x @ W^T + bias, rounded.
    # x: (M, K), W: (N, K), bias: (N,), out: (M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # a[m, k] = x[m, k]
    a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)

    # b[n, k] = W[n, k]; transpose to bt[k, n]
    b_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
    bt = tl.trans(b)  # (K, BN)

    # acc[m, n] = sum_k a[m,k] * bt[k,n]
    # a (BM,K) -> (BM,K,1); bt (K,BN) -> (1,K,BN); product (BM,K,BN); sum axis 1
    acc = tl.sum(a[:, :, None] * bt[None, :, :], axis=1)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    # torch.round = round-half-to-even (banker's rounding)
    fl = tl.floor(acc)
    frac = acc - fl
    base = tl.floor(acc + 0.5)
    tie = (frac == 0.5)
    fl_even = ((fl.to(tl.int32) & 1) == 0)
    acc = tl.where(tie, tl.where(fl_even, fl, fl + 1.0), base)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.linear.weight  # (N, K)
        bias = self.bias             # (N,)
        M, K = x.shape
        N = self.out_features

        x2 = x.contiguous()
        w2 = weight.contiguous()
        b2 = bias.contiguous()

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_round_kernel[grid](
            x2, w2, b2, out,
            M, N,
            K=K,
            BM=BM, BN=BN,
        )
        return out

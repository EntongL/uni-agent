import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_act_kernel(X, W, Bias, Y, M, K, N, BLOCK_SIZE: tl.constexpr):
    """Y[m,n] = sum_k (hardswish(tanh(X[m,k])) * W[k,n]) + Bias[n]

    One program computes one output tile of shape (BM, BN).
    """
    BM: tl.constexpr = 16
    BN: tl.constexpr = 16

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_SIZE):
        offs_k = k0 + tl.arange(0, BLOCK_SIZE)
        mask_k = offs_k < K
        a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # fused elementwise: hardswish(tanh(x)) in fp32
        a_tanh = tl.math.tanh(a.to(tl.float32))
        a_hw = a_tanh * tl.minimum(a_tanh + 3.0, 6.0) * (1.0 / 6.0)
        b_ptrs = W + offs_k[:, None] * N + offs_n[None, :]
        b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a_hw.to(b.dtype), b)

    bias_ptrs = Bias + offs_n
    bias = tl.load(bias_ptrs, mask=mask_n, other=0.0)
    acc = acc + bias[None, :].to(acc.dtype)

    out_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        K = in_features
        N = in_features
        # Stateful Linear weights: weight [N, K] (nn.Linear layout), bias [N]
        self.weight = nn.Parameter(torch.randn(N, K, dtype=torch.float32) * 0.02)
        self.bias = nn.Parameter(torch.zeros(N, dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        y = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, 16), triton.cdiv(N, 16))
        _fused_act_kernel[grid](x, self.weight, self.bias, y, M, K, N, BLOCK_SIZE=BLOCK_SIZE)
        return y

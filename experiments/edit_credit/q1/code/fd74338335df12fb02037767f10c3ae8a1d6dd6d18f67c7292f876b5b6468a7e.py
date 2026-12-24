import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(
    X,          # (M, K) input, fp32
    W,          # (N, K) weight, fp32
    B,          # (N,) bias, fp32
    OUT,        # (M, N) output, fp32
    M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    offs_k = tl.arange(0, BK)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        # fused hardtanh: clamp to [0,1]
        a = tl.minimum(tl.maximum(a, 0.0), 1.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight
        B = self.linear.bias

        x = x.contiguous()
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _hardtanh_linear_kernel[grid](
            x, W, B, out, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out

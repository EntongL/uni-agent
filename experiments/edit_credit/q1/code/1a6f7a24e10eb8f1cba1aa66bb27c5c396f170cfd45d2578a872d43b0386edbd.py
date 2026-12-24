import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                  M, N,
                                  BM: tl.constexpr, BN: tl.constexpr):
    # x: (M, N) already transformed? No - we do tanh+hardswish inside
    # Actually do elementwise first then GEMM
    # This kernel does: out = tanh_hardswish(x) @ W^T + b
    # x: (M, K), W: (N, K), b: (N,)
    # out: (M, N)
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    # Load x tile and apply tanh + hardswish
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BN)  # reuse BN as K tile since K==N here

    # We need to load full K dimension for x row
    # K = N = 128, so load all at once
    x_tile = tl.load(x_ptr + offs_m[:, None] * N + tl.arange(0, N)[None, :])
    # Apply tanh
    x_tile = tl.math.tanh(x_tile)
    # Apply hardswish: x * relu6(x + 3) / 6
    x_tile = x_tile * tl.minimum(tl.maximum(x_tile + 3, 0), 6) / 6

    # Load W tile: W is (N, K), we need W[pid_n*BN:(pid_n+1)*BN, :]
    offs_n = pid_n * BN + tl.arange(0, BN)
    w_tile = tl.load(w_ptr + offs_n[:, None] * N + tl.arange(0, N)[None, :])

    # Compute: out = x_tile @ w_tile^T
    result = tl.dot(x_tile, tl.trans(w_tile))

    # Load bias
    bias = tl.load(b_ptr + offs_n)
    result += bias[None, :]

    # Store
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result)


@triton.jit
def _fused_tanh_hardswish_linear(x_ptr, w_ptr, b_ptr, out_ptr,
                                 M, N,
                                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # Accumulator
    acc = tl.zeros((BM, BN), dtype=torch.float32)

    for k_start in range(0, N, BK):
        offs_k = k_start + tl.arange(0, BK)
        # Load x tile (M, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * N + offs_k[None, :],
                         mask=mask_m[:, None], other=0.0)
        # Apply tanh + hardswish
        x_tile = tl.math.tanh(x_tile)
        x_tile = x_tile * tl.minimum(tl.maximum(x_tile + 3, 0), 6) / 6

        # Load W tile (BN, BK) - W is stored as (N, K)
        w_tile = tl.load(w_ptr + offs_n[:, None] * N + offs_k[None, :],
                         mask=mask_n[:, None], other=0.0)

        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Load bias
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    # Store
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        # Match reference: linear has weight (in_features, in_features) and bias (in_features,)
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # x: (M, K) where K = in_features
        # W: (N, K) = linear.weight, b: (N,) = linear.bias
        M = x.shape[0]
        N = self.in_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64 if M >= 64 else 32
        BN = 64
        BK = 32

        grid = ((M // BM) * (N // BN),)
        _fused_tanh_hardswish_linear_kernel[(grid,)](
            x, self.linear.weight, self.linear.bias, out,
            M, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out

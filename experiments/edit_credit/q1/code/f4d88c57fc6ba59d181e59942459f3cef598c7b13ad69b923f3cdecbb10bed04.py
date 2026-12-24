import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_clip_gemm_kernel(
    X, W, B, Y,
    M, N, K,
    clip_min, clip_max,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    for _k_iter in range(0, tl.cdiv(K, BK)):
        k_start = _k_iter * BK
        k_mask = (k_start + offs_k) < K

        x_mask = (offs_m[:, None] < M) & (k_mask[None, :])
        w_mask = (offs_n[None, :] < N) & (k_mask[:, None])

        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        # SiLU: x * sigmoid(x)
        silu_x = x_tile * tl.sigmoid(x_tile)
        # Clip
        silu_x = tl.maximum(silu_x, clip_min)
        silu_x = tl.minimum(silu_x, clip_max)

        # w_tile shape: (BK, BN)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)

        acc = tl.dot(silu_x, w_tile, acc)

        x_ptrs += BK
        w_ptrs += BK

    # Add bias
    bias_mask = offs_n < N
    bias = tl.load(B + offs_n, mask=bias_mask, other=0.0)
    acc += bias[None, :]

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptrs, acc, mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.linear = nn.Linear(input_features, output_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features

        W = self.linear.weight  # [N, K]
        B = self.linear.bias    # [N]

        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N), 128)
        BK = min(triton.next_power_of_2(K), 64)

        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_clip_gemm_kernel[grid](
            x, W, B, Y,
            M, N, K,
            self.clip_min, self.clip_max,
            BM=BM, BN=BN, BK=BK,
        )
        return Y

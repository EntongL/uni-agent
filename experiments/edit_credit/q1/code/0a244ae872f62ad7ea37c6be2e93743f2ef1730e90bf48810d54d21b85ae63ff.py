import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # X is (M, K), W is (N, K)
    # We compute OUT = relu(X @ W^T + B)
    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)

    k_steps = K // BK
    for ks in tl.range(0, k_steps):
        k_mask = (offs_k[None, :] + ks * BK) < K

        x_mask = mask_m[:, None] & ((offs_k[None, :] + ks * BK) < K)
        w_mask = mask_n[None, :] & ((offs_k[:, None] + ks * BK) < K)

        x_tile = tl.load(X_ptr + offs_m[:, None] * K + (offs_k[None, :] + ks * BK), mask=x_mask, other=0.0)
        w_tile = tl.load(W_ptr + offs_n[None, :] * K + (offs_k[:, None] + ks * BK), mask=w_mask, other=0.0)

        acc = tl.dot(x_tile, w_tile, acc)

    # Load bias and add
    b_val = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + b_val[None, :]

    # ReLU
    acc = tl.maximum(acc, 0.0)

    # Store output
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        w = self.linear.weight  # (N, K)
        if self.has_bias:
            b = self.linear.bias  # (N,)
        else:
            b = torch.zeros(N, device=x.device, dtype=x.dtype)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Block sizes for tl.dot (min 16x16x16)
        BM = 16
        BN = 32
        BK = 32

        grid_m = triton.cdiv(M, BM)
        grid_n = triton.cdiv(N, BN)

        _fused_linear_relu[(grid_m, grid_n)](
            x, w, b, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        return out

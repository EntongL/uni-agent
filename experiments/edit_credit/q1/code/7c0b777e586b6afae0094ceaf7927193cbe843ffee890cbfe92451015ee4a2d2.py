import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_leaky_relu_kernel(
    x,          # (M, K) input
    w,          # (N, K) weight
    b,          # (N,) bias
    out,        # (M, N) output
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x + (offs_m[:, None] * K) + offs_k[None, :]
    w_ptrs = w + (offs_n[:, None] * K) + offs_k[None, :]

    mask_m_row = (offs_m < M)[:, None]
    mask_n_row = (offs_n < N)[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=torch.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x_block = tl.load(x_ptrs, mask=mask_m_row, other=0.0)
        w_block = tl.load(w_ptrs, mask=mask_n_row, other=0.0)
        acc += tl.dot(x_block, tl.trans(w_block))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b + offs_n)
    lin = acc + bias[None, :]

    # mish: x * sigmoid(x)
    mish = lin * tl.sigmoid(lin)
    # leaky relu with negative_slope 0.01
    y = tl.where(mish >= 0, mish, mish * 0.01)

    out_ptrs = out + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, y.to(out.dtype.element_ty), mask=(offs_m < M)[:, None] & (offs_n < N)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.linear.weight   # (N, K)
        bias = self.linear.bias       # (N,)
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_mish_leaky_relu_kernel[grid](
            x, weight, bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

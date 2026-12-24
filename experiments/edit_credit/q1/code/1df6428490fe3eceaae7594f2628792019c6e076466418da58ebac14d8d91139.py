import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_leaky_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                   M, N, K,
                                   BLOCK_M: tl.constexpr,
                                   BLOCK_N: tl.constexpr,
                                   BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K], out = x @ W^T + b
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=torch.float32)
    for _ in range(0, K, BLOCK_K):
        x_block = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w_block = tl.load(w_ptrs)
        acc += tl.dot(x_block, w_block)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    # MiSH: x * tanh(softplus(x)), softplus(x) = ln(1 + exp(x))
    # Use stable computation
    # mish(x) = x * tanh(ln(1+exp(x)))
    x_acc = acc
    # stable softplus
    max_val = tl.maximum(x_acc, 0)
    exp_shifted = tl.exp(x_acc - max_val)  # but need softplus carefully

    # softplus stable: max(x,0) + ln(1+exp(-|x|))
    ax = tl.abs(x_acc)
    softplus = tl.maximum(x_acc, 0) + tl.log(1 + tl.exp(-ax))
    tanh_sp = tl.math.tanh(softplus)
    mish_out = x_acc * tanh_sp

    # LeakyReLU with negative_slope=0.01
    result = tl.where(mish_out >= 0, mish_out, 0.01 * mish_out)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_mish_leaky_relu_kernel[grid](x, w, b, out, M, N, K,
                                             BLOCK_M=BLOCK_M,
                                             BLOCK_N=BLOCK_N,
                                             BLOCK_K=BLOCK_K)
        return out

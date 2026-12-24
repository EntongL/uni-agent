import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_mish_leaky_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                    M, N, K,
                                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = x_ptr + rm[:, None] * K + tl.arange(0, BLOCK_K)[None, :]
    w_ptrs = w_ptr + rn[:, None] * K + tl.arange(0, BLOCK_K)[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=torch.float32)
    for _ in range(0, K, BLOCK_K):
        x_block = tl.load(x_ptrs)
        w_block = tl.load(w_ptrs)
        acc += tl.dot(x_block, tl.trans(w_block))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(b_ptr + rn)
    acc += b[None, :]

    # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
    softplus = tl.log(1 + tl.exp(acc))
    mish = acc * tl.math.tanh(softplus)

    # leaky_relu with negative_slope=0.01
    out = tl.where(mish > 0, mish, 0.01 * mish)

    out_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out)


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

        BLOCK_M = min(64, triton.next_power_of_2(M))
        BLOCK_N = min(64, triton.next_power_of_2(N))
        BLOCK_K = min(32, triton.next_power_of_2(K))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_mish_leaky_relu_kernel[grid](x, w, b, out, M, N, K,
                                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out

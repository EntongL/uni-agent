import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + (offs_m[:, None] * K + offs_k[None, :])
    w_ptrs = w_ptr + (offs_n[None, :] * K + offs_k[:, None])

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    bias = tl.load(b_ptr + offs_n)
    acc += bias[None, :]

    idx = tl.argmax(acc, axis=1)
    tl.store(out_ptr + offs_m, idx)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        weight = self.linear.weight  # (N, K)
        bias = self.linear.bias  # (N,)
        argmax_out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_M = 32
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = 32
        grid = (M // BLOCK_M,)
        _linear_argmax_kernel[grid](
            x, weight, bias, argmax_out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return argmax_out

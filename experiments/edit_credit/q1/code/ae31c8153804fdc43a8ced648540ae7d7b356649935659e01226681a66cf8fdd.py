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
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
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

    tl.store(out_ptr + (offs_m[:, None] * N + offs_n[None, :]), acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _argmax_kernel(
    out_ptr, res_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(out_ptr + row * N + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals)
    idx = tl.argmax(vals)
    tl.store(res_ptr + row, idx)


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
        result = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_argmax_kernel[grid](
            x, weight, bias, result, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        argmax_out = torch.empty((M,), device=x.device, dtype=torch.int64)
        BLOCK_N_ARGMAX = triton.next_power_of_2(N)
        _argmax_kernel[(M,)](
            result, argmax_out, N,
            BLOCK_N=BLOCK_N_ARGMAX,
            num_warps=4,
        )
        return argmax_out

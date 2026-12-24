import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lt_gemm_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # out[m, n] = (x[m,:] @ W[n,:] + b[n]) < bias[n]
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    lin = acc
    b_lin = tl.load(b_ptr + offs_n)
    lin = lin + b_lin[None, :]
    bias_val = tl.load(bias_ptr + offs_n)
    mask_m = offs_m < M
    res = (lin < bias_val[None, :]) & mask_m[:, None]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask_m[:, None])


def _pick_block_k(k):
    if k >= 128:
        return 64
    if k >= 64:
        return 32
    return 16


def _lt_gemm(x, w, b, bias):
    M, K = x.shape
    N = w.shape[0]
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = _pick_block_k(K)
    GROUP_M = 8
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    out = torch.empty((M, N), device=x.device, dtype=torch.bool)
    _lt_gemm_kernel[grid](
        x, w, b, bias, out,
        M, N, K,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        if b is None:
            b = torch.zeros((w.shape[0],), device=x.device, dtype=x.dtype)
        return _lt_gemm(x, w, b, self.bias)

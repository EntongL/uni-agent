import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_gemm_kernel(
    X_ptr,          # (M, K)
    W_ptr,          # (N, K)  linear weight
    B_ptr,          # (N,)    linear bias
    Bias_ptr,       # (N,)    extra bias
    C_ptr,          # (M, N)
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs)
        a = tl.sigmoid(a)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n)
    ebias = tl.load(Bias_ptr + offs_n)
    acc += (bias + ebias)[None, :]

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=mask)


def _sigmoid_linear(x, weight, bias, extra_bias):
    M, K = x.shape
    N = weight.shape[0]
    x2 = x.contiguous()
    w = weight.contiguous()
    c = torch.empty((M, N), device=x.device, dtype=x.dtype)

    BM = min(32, triton.next_power_of_2(M))
    BN = min(32, triton.next_power_of_2(N))
    BK = min(32, triton.next_power_of_2(K))
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _sigmoid_gemm_kernel[grid](
        x2, w, bias, extra_bias, c,
        M, N, K,
        BM=BM, BN=BN, BK=BK, GROUP_M=8,
    )
    return c


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return _sigmoid_linear(x, self.linear.weight, self.linear.bias, self.bias)

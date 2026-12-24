import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    A_ptr, W_ptr, B_ptr, C_ptr,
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

    # A: [M, K] (activation), W: [N, K] (nn.Linear weight)
    a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    for _ in range(0, K // BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        # C[m, n] += sum_k A[m,k] * W[n,k]
        a_3 = tl.expand_dims(a, axis=2)          # [BM, BK, 1]
        w_3 = tl.expand_dims(w, axis=1)          # [1, BK, BN]
        prod = tl.make_shape_compatible(a_3, w_3)  # [BM, BK, BN]
        acc += tl.sum(prod, axis=1)
        a_ptrs += BK
        w_ptrs += BK

    # add nn.Linear bias (row per output feature)
    lb = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    lb_row = tl.expand_dims(lb, axis=0)         # [1, BN]
    acc += tl.make_shape_compatible(acc, lb_row)

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _gelu_add_kernel(
    C_ptr, Bias_ptr, Out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    c = tl.load(c_ptrs, mask=mask, other=0.0)

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    SQRT2_INV: tl.constexpr = 0.7071067811865476
    x = c.to(tl.float32)
    erf_x = tl.math.erf(x * SQRT2_INV)
    gelu = (0.5 * x * (1.0 + erf_x)).to(c.dtype)

    bias = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0)
    out = tl.make_shape_compatible(gelu, tl.expand_dims(bias, axis=0))
    out = gelu + out

    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        K = x.shape[1]
        M = x.numel() // K
        N = self.out_features

        x2d = x.reshape(M, K)
        weight = self.linear.weight      # [N, K]
        lin_bias = self.linear.bias      # [N]

        C = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
        Out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        BM = 32
        BN = 32
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](x2d, weight, lin_bias, C, M, N, K, BM=BM, BN=BN, BK=BK)

        gBM = 32
        gBN = 32
        grid2 = (triton.cdiv(M, gBM), triton.cdiv(N, gBN))
        _gelu_add_kernel[grid2](C, self.bias, Out, M, N, BM=gBM, BN=gBN)

        return Out.reshape(x.shape)

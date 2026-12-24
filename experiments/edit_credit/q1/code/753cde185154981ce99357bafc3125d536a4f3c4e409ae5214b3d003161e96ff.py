import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_sigmoid_kernel(
    A_ptr, B_ptr, C_ptr, bias_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_rem = K - _k * BLOCK_SIZE_K
        k_mask = offs_k < k_rem
        a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    s1 = tl.sigmoid(acc)
    s2 = tl.sigmoid(s1)
    out = s2.to(C_ptr.dtype.element_ty)

    c_ptrs = C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(n):
    return max(16, 1 << (n - 1).bit_length())


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias

        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        M, K = x2.shape
        N = self.out_features

        out = torch.empty((M, N), device=x2.device, dtype=x2.dtype)

        BM = _next_pow2(M)
        BN = 64
        BK = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_linear_sigmoid_kernel[grid](
            x2, weight, out, bias,
            M, N, K,
            x2.stride(0), x2.stride(1),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
            BLOCK_SIZE_K=BK,
        )
        return out.reshape(lead + (N,))

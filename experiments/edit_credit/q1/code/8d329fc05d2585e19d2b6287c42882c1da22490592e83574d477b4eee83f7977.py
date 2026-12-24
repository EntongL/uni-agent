import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_kernel(
    A, B, C, Bias,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # C[M, N] = A[M, K] @ B[N, K]^T + Bias[N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    if HAS_BIAS:
        bias = tl.load(Bias + offs_n)
        acc = acc + bias[None, :].to(acc.dtype)

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N1 = self.hidden_features
        N2 = self.output_features
        H = self.hidden_features

        x1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM1, BN1, BK1 = 16, 64, 128
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _gemm_bias_kernel[grid1](
            x, self.weight1, x1, self.bias1,
            M, N1, K,
            x.stride(0), x.stride(1),
            self.weight1.stride(0), self.weight1.stride(1),
            x1.stride(0), x1.stride(1),
            BM=BM1, BN=BN1, BK=BK1,
            HAS_BIAS=True,
        )

        x2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 16, 64, 128
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_bias_kernel[grid2](
            x1, self.weight2, x2, self.bias2,
            M, N2, H,
            x1.stride(0), x1.stride(1),
            self.weight2.stride(0), self.weight2.stride(1),
            x2.stride(0), x2.stride(1),
            BM=BM2, BN=BN2, BK=BK2,
            HAS_BIAS=True,
        )
        return x2

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    A, B, C, BIAS,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    KPAD: tl.constexpr,
):
    # C[M, N] = A[M, K] @ B[N, K]^T + BIAS[N]
    # Bias is folded into the GEMM as an extra K column (ones x bias) so the
    # whole affine op is a single fp32 dot, matching cuBLAS bias-column numerics.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, KPAD)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        kmask = offs_k < K
        a = tl.load(a_ptrs, mask=kmask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=kmask[:, None], other=0.0)
        a = tl.where(offs_k[:, None] == K, 1.0, a)
        b = tl.where(offs_k[:, None] == K, tl.load(BIAS + offs_n), b)
        acc += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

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

        # Layer 1: x[M,K] @ W1[N1,K]^T + b1  -> keep fp32 for the intermediate.
        x1 = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        a1 = torch.cat([x, torch.ones((M, 1), device=x.device, dtype=x.dtype)], dim=1)
        b1 = torch.cat([self.weight1, self.bias1[:, None].to(self.weight1.dtype)], dim=1)
        KPAD1 = triton.cdiv(K + 1, 64) * 64
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N1, 64))](
            a1, b1, x1, self.bias1,
            M, N1, K,
            a1.stride(0), a1.stride(1),
            b1.stride(0), b1.stride(1),
            x1.stride(0), x1.stride(1),
            BM=16, BN=64, BK=64, KPAD=KPAD1,
        )

        # Layer 2: x1[M,H] @ W2[N2,H]^T + b2 -> final fp16 output.
        x2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        a2 = torch.cat([x1, torch.ones((M, 1), device=x1.device, dtype=torch.float32)], dim=1)
        b2 = torch.cat([self.weight2, self.bias2[:, None].to(self.weight2.dtype)], dim=1)
        KPAD2 = triton.cdiv(H + 1, 64) * 64
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N2, 64))](
            a2, b2, x2, self.bias2,
            M, N2, H,
            a2.stride(0), a2.stride(1),
            b2.stride(0), b2.stride(1),
            x2.stride(0), x2.stride(1),
            BM=16, BN=64, BK=64, KPAD=KPAD2,
        )
        return x2

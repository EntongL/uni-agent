import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    A, A1, B, B1, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # C[M, N] = A[M, K] @ B[N, K]^T + B1[N] (bias folded into the fp32 dot).
    # A1 is a ones column (M,1) and B1 holds the bias (N,1), so the bias term
    # A1 @ B1^T is a single-column dot added inside the same fp32 accumulator.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    offs_k1 = tl.arange(0, 1)

    a_ptrs = A + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk)
    a1_ptrs = A1 + (offs_m[:, None] * stride_am + offs_k1[None, :] * stride_ak)
    b1_ptrs = B1 + (offs_n[None, :] * stride_bn + offs_k1[:, None] * stride_bk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    # Bias as a one-column dot: [BM,1] @ [1,BN] -> [BM,BN], added in fp32.
    a1 = tl.load(a1_ptrs)
    b1 = tl.load(b1_ptrs)
    acc += tl.dot(a1, b1, allow_tf32=False)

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
        ones = torch.ones((M, 1), device=x.device, dtype=x.dtype)

        # Layer 1 -> fp32 intermediate.
        x1 = torch.empty((M, N1), device=x.device, dtype=torch.float32)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N1, 64))](
            x, ones, self.weight1, self.bias1, x1,
            M, N1, K,
            x.stride(0), x.stride(1),
            self.weight1.stride(0), self.weight1.stride(1),
            x1.stride(0), x1.stride(1),
            BM=16, BN=64, BK=64,
        )

        # Layer 2 -> final fp16 output.
        x2 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        ones32 = torch.ones((M, 1), device=x1.device, dtype=torch.float32)
        _linear_kernel[(triton.cdiv(M, 16), triton.cdiv(N2, 64))](
            x1, ones32, self.weight2, self.bias2, x2,
            M, N2, H,
            x1.stride(0), x1.stride(1),
            self.weight2.stride(0), self.weight2.stride(1),
            x2.stride(0), x2.stride(1),
            BM=16, BN=64, BK=64,
        )
        return x2

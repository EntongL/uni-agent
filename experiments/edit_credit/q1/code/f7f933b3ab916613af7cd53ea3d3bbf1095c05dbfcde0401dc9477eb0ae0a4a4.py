import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_bias_kernel(A, W, Bias, Out,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    GROUP_M: tl.constexpr):
    # C[M, N] = A[M, K] @ W[N, K].T + Bias[N]
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + (offs_m[:, None] * K + offs_k[None, :])
    w_ptrs = W + (offs_n[None, :] * K + offs_k[:, None])

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    a_mask = offs_m[:, None] < M
    w_mask = offs_n[None, :] < N
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK
        w_ptrs += BK * K

    bias = tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M, K = x.shape
        N = self.hidden_features
        x = x.contiguous()

        h = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 32
        BK = 32
        _mm_bias_kernel[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](
            x, self.weight1, self.bias1, h,
            M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )

        M2, K2 = h.shape
        N2 = self.output_features
        out = torch.empty((M2, N2), device=x.device, dtype=x.dtype)
        _mm_bias_kernel[(triton.cdiv(M2, BM) * triton.cdiv(N2, BN),)](
            h, self.weight2, self.bias2, out,
            M2, N2, K2,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return out

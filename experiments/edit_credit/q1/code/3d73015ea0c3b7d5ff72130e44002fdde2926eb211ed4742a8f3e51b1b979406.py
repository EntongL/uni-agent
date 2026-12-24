import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Out,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP_M: tl.constexpr):
    # Computes Out[M, N] = X[M, K] @ W[N, K]^T + B[N]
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

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    # W is [N, K]; we want W[n, k], so address = W + offs_n * K + offs_k
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        k_mask = offs_k < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=out_mask)


def _pick_block(K):
    if K >= 128:
        return 64, 64, 64
    if K >= 32:
        return 32, 64, 32
    return 16, 64, 16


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
        M = x.shape[0]
        x = x.contiguous()
        h1 = self.hidden_features
        i1 = self.input_features
        o2 = self.output_features
        # Reference runs two separate F.linear calls, so the hidden layer h is
        # materialized (rounded) to the model dtype before the second GEMM.
        # Mirror that: round h to fp32 between the two kernels so GEMM2 sees the
        # same rounded h the reference sees.
        h_dtype = torch.float32 if x.dtype == torch.float16 else x.dtype

        # Layer 1: h = x @ W1^T + b1   -> h [M, h1]
        h = torch.empty((M, h1), dtype=h_dtype, device=x.device)
        BM1, BN1, BK1 = _pick_block(i1)
        grid1 = (triton.cdiv(M, BM1) * triton.cdiv(h1, BN1),)
        _linear_kernel[grid1](
            x, self.weight1, self.bias1, h,
            M, h1, i1,
            BM=BM1, BN=BN1, BK=BK1, GROUP_M=8,
            num_warps=4, num_stages=3,
        )

        # Layer 2: y = h @ W2^T + b2   -> y [M, o2]
        y = torch.empty((M, o2), dtype=x.dtype, device=x.device)
        BM2, BN2, BK2 = _pick_block(h1)
        grid2 = (triton.cdiv(M, BM2) * triton.cdiv(o2, BN2),)
        _linear_kernel[grid2](
            h, self.weight2, self.bias2, y,
            M, o2, h1,
            BM=BM2, BN=BN2, BK=BK2, GROUP_M=8,
            num_warps=4, num_stages=3,
        )

        return y

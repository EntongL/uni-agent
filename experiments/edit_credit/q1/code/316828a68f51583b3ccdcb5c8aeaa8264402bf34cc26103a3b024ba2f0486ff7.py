import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gemm_softplus_relu_kernel(
    A, W, BIAS, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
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

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # W has shape [N, K]; element W[n, k] at W + n*K + k
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        # a[BM,BK] x w[BN,BK]^T
        acc = tl.dot(a, tl.trans(w), acc)
        a_ptrs += BK
        w_ptrs += BK

    # bias: b[n]
    b = tl.load(BIAS + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += b[None, :]

    # relu then softplus in fp32
    acc = tl.maximum(acc, 0.0)
    out = tl.math.log1p(tl.exp(acc))

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, out.to(C.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = 512
        self.linear1 = nn.Linear(in_features, self.out_features)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.contiguous()
        W = self.linear1.weight.contiguous()  # [N=512, K=128]
        bias = self.linear1.bias.contiguous()  # [N=512]

        M, K = x.shape
        N = self.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = 64
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _gemm_softplus_relu_kernel[grid](
            x, W, bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_linear_kernel(X, W, B, Y,
                            M, N, K,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                            GROUP_M: tl.constexpr):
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

    x_ptrs = X + (offs_m[:, None] * K + offs_k[None, :])
    # W is [N, K] (nn.Linear weight); we want W[n, k]
    w_ptrs = W + (offs_n[:, None] * K + offs_k[None, :])

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        a = tl.minimum(tl.maximum(a, 0.0), 1.0)  # hardtanh clamp [0,1]
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    y_ptrs = Y + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(y_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.hardtanh = nn.Hardtanh(min_val=0.0, max_val=1.0)
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32
        GROUP_M = 8
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _hardtanh_linear_kernel[grid](
            x, w, b, y, M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
        )
        return y

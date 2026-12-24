import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_kernel(A, B, BIAS, C, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      ACTIVATION: tl.constexpr):
    # C[M, N] = A[M, K] @ B[N, K]^T + BIAS[N]
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK

    if ACTIVATION == 1:
        acc = tl.maximum(acc, 0.0)

    bias = tl.load(BIAS + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


@triton.jit
def _clamp_kernel(X, numel, min_val, max_val, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, min_val)
    x = tl.minimum(x, max_val)
    tl.store(X + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        M, K = x.shape
        l1 = self.module_dict["linear1"]
        l2 = self.module_dict["linear2"]
        W1 = l1.weight
        b1 = l1.bias
        W2 = l2.weight
        b2 = l2.bias

        N1 = W1.shape[0]
        N2 = W2.shape[0]
        K2 = W2.shape[1]

        BM = 16
        BN = 16
        BK = 16

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        grid1 = (triton.cdiv(M, BM) * triton.cdiv(N1, BN),)
        _gemm_bias_kernel[grid1](x, W1, b1, h, M, N1, K, BM, BN, BK, 1)

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(M, BM) * triton.cdiv(N2, BN),)
        _gemm_bias_kernel[grid2](h, W2, b2, out, M, N2, K2, BM, BN, BK, 0)

        numel = M * N2
        BLOCK = 1024
        _clamp_kernel[(triton.cdiv(numel, BLOCK),)](out, numel, self.clamp_min, self.clamp_max, BLOCK)

        return out

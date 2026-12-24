import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(A, B, C, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 ACTIVATION: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    if ACTIVATION == 1:
        acc = tl.maximum(acc, 0.0)

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


@triton.jit
def _clamp_kernel(X, M, N, K, min_val, max_val, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (M * N)
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, min_val)
    x = tl.minimum(x, max_val)
    tl.store(X + offs, x, mask=mask)


def _launch_gemm(a, b, c, M, N, K, activation):
    BM = 16
    BN = 16
    BK = 16
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _gemm_kernel[grid](a, b, c, M, N, K, BM, BN, BK, activation)
    return c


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

        # h = W1 @ x^T + b1, relu
        h = torch.empty((N1, M), device=x.device, dtype=x.dtype)
        _launch_gemm(W1, x, h, N1, M, K, 1)
        h += b1[:, None]

        # out = W2 @ h + b2
        out = torch.empty((N2, M), device=x.device, dtype=x.dtype)
        _launch_gemm(W2, h, out, N2, M, K2, 0)
        out += b2[:, None]

        # clamp in place
        total = N2 * M
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _clamp_kernel[grid](out, M, N2, K2, self.clamp_min, self.clamp_max, BLOCK)

        return out.t().contiguous()

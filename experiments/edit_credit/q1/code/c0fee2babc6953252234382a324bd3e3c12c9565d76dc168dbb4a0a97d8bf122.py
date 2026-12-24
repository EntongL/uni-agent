import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Y, M, K, N,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   ACTIVATION: tl.constexpr):
    # Y[m, n] = sum_k X[m, k] * W[n, k] + B[n]; optional ReLU.
    # X: [M, K] contiguous, W: [N, K] contiguous, B: [N], Y: [M, N] contiguous.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    a_ptrs = X + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    b_ptrs = W + offs_n[:, None] * K + tl.arange(0, BK)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b.T)
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]
    if ACTIVATION == 1:
        acc = tl.maximum(acc, 0.0)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc.to(Y.dtype.element_ty))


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
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.w1 = module_dict["linear1"].weight
        self.b1 = module_dict["linear1"].bias
        self.w2 = module_dict["linear2"].weight
        self.b2 = module_dict["linear2"].bias

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        w1, b1 = self.w1, self.b1
        w2, b2 = self.w2, self.b2
        N1 = w1.shape[0]
        N2 = w2.shape[0]
        K2 = w2.shape[1]

        BM = 16
        BN = 16
        BK = 16

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N1, BN))](
            x, w1, b1, h, M, K, N1, BM, BN, BK, 1)

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        _linear_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            h, w2, b2, out, M, K2, N2, BM, BN, BK, 0)

        numel = M * N2
        BLOCK = 1024
        _clamp_kernel[(triton.cdiv(numel, BLOCK),)](out, numel, self.clamp_min, self.clamp_max, BLOCK)

        return out

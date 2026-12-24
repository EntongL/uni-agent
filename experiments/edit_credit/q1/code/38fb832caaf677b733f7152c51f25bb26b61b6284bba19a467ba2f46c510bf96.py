import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_bias_kernel(X, W, BIAS, OUT, M, K, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr, ACTIVATION: tl.constexpr):
    # OUT[M, N] = X[M, K] @ W[N, K]^T + BIAS[N]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    if ACTIVATION == 1:
        acc = tl.maximum(acc, 0.0)

    bias = tl.load(BIAS + offs_n)
    acc = acc + bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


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

        BM, BN, BK = 16, 16, 16

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        _linear_bias_kernel[(triton.cdiv(M, BM), triton.cdiv(N1, BN))](
            x, W1, b1, h, M, K, N1, BM, BN, BK, 1)

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        _linear_bias_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            h, W2, b2, out, M, K2, N2, BM, BN, BK, 0)

        numel = M * N2
        BLOCK = 1024
        _clamp_kernel[(triton.cdiv(numel, BLOCK),)](out, numel, self.clamp_min, self.clamp_max, BLOCK)

        return out

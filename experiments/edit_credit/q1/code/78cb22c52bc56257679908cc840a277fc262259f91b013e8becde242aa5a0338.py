import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_forward_kernel(X, W1, B1, W2, B2, Y, M, K,
                          N1: tl.constexpr, N2: tl.constexpr,
                          clamp_min, clamp_max,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Fuse the whole forward into a single launch:
    #   h = relu(x @ W1^T + b1)          [M, N1]
    #   out = clamp(h @ W2^T + b2)       [M, N2]
    # One (m, n) program computes one [BM, BN] tile of OUT.
    # X: [M, K] contig, W1: [N1, K] contig, B1: [N1],
    # W2: [N2, N1] contig, B2: [N2], Y: [M, N2] contig.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # ---- Stage 1: compute the relu'd hidden tile H[BM, N1] ----
    h = tl.zeros((BM, N1), dtype=tl.float32)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w1_ptrs = W1 + tl.arange(0, N1)[:, None] * K + offs_k[None, :]
    for _ in range(0, K, BK):
        x = tl.load(x_ptrs)
        w1 = tl.load(w1_ptrs)
        h += tl.dot(x, w1.T)
        x_ptrs += BK
        w1_ptrs += BK
    b1 = tl.load(B1 + tl.arange(0, N1))
    h = tl.maximum(h + b1[None, :], 0.0)

    # ---- Stage 2: reduce H[BM, N1] @ W2^T over N1, add bias, clamp ----
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    w2_ptrs = W2 + offs_n[:, None] * N1 + tl.arange(0, N1)[None, :]
    for _ in range(0, N1, BK):
        w2 = tl.load(w2_ptrs)
        acc += tl.dot(h, w2.T)
        w2_ptrs += BK
    b2 = tl.load(B2 + offs_n)
    acc = acc + b2[None, :]
    acc = tl.maximum(acc, clamp_min)
    acc = tl.minimum(acc, clamp_max)

    tl.store(Y + offs_m[:, None] * N2 + offs_n[None, :], acc.to(Y.dtype.element_ty))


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

        BM = 16
        BN = 16
        BK = 16

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        _fused_forward_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            x, w1, b1, w2, b2, out, M, K, N1, N2,
            self.clamp_min, self.clamp_max, BM, BN, BK)

        return out

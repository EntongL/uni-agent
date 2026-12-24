import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_kernel(A, B, Bias, C,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A: (M, K), B: (N, K) -> C = A @ B.T + Bias, C: (M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a_tile = tl.load(a_ptrs)
        b_tile = tl.load(b_ptrs)
        acc += tl.dot(a_tile, tl.trans(b_tile))
        a_ptrs += BK
        b_ptrs += BK

    bias = tl.load(Bias + offs_n)
    acc += bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _log2_abs_kernel(X, Y, total_elems,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features), "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape  # batch_size, in_features
        N1 = self.out_features  # out_features from linear1
        K2 = N1  # in_features for linear2 = out_features from linear1
        N2 = self.out_features  # out_features from linear2

        W1 = self.module_dict["linear1"].weight  # (N1, K)
        b1 = self.module_dict["linear1"].bias    # (N1,)
        W2 = self.module_dict["linear2"].weight  # (N2, K2)
        b2 = self.module_dict["linear2"].bias    # (N2,)

        x_contig = x.contiguous()
        W1_contig = W1.contiguous()
        W2_contig = W2.contiguous()

        # Step 1: y1 = x @ W1.T + b1, shape (M, N1)
        y1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 16, 16
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_bias_kernel[grid1](x_contig, W1_contig, b1, y1, M, N1, K,
                                 BM=BM, BN=BN, BK=BK)

        # Step 2: y2 = log2(abs(y1) + 1e-6), shape (M, N1)
        y2 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        total_elems = M * N1
        BLOCK_SIZE = 256
        grid2 = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _log2_abs_kernel[grid2](y1, y2, total_elems, BLOCK_SIZE=BLOCK_SIZE)

        # Step 3: y3 = y2 @ W2.T + b2, shape (M, N2)
        y3 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 16, 16, 16
        grid3 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_bias_kernel[grid3](y2, W2_contig, b2, y3, M, N2, K2,
                                 BM=BM2, BN=BN2, BK=BK2)

        return y3

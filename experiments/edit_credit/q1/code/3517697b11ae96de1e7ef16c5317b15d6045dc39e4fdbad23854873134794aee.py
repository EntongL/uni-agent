import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_no_dot(A, B, Bias, C,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # A: (M, K) row-major, B: (N, K) row-major -> C = A @ B.T + Bias, C: (M, N)
    # Avoid tl.dot, use explicit multiply-sum for precision
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        current_k = k_start + offs_k  # (BK,)
        # Load A tile: (BM, BK)
        a_tile = tl.load(A + offs_m[:, None] * K + current_k[None, :])  # (BM, BK)
        # Load B tile: (BN, BK)
        b_tile = tl.load(B + offs_n[:, None] * K + current_k[None, :])  # (BN, BK)
        # acc[i,j] += sum_k a_tile[i,k] * b_tile[j,k]
        # a_tile[:, None, :] : (BM, 1, BK)
        # b_tile[None, :, :] : (1, BN, BK)
        # product : (BM, BN, BK)
        # sum over axis 2 : (BM, BN)
        product = a_tile[:, None, :] * b_tile[None, :, :]  # (BM, BN, BK)
        acc += tl.sum(product, axis=2)

    bias = tl.load(Bias + offs_n)  # (BN,)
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
        M, K = x.shape  # 64, 128
        N1 = self.out_features  # 256
        K2 = N1  # 256
        N2 = self.out_features  # 256

        W1 = self.module_dict["linear1"].weight.contiguous()  # (N1, K) = (256, 128)
        b1 = self.module_dict["linear1"].bias.contiguous()    # (N1,)
        W2 = self.module_dict["linear2"].weight.contiguous()  # (N2, K2) = (256, 256)
        b2 = self.module_dict["linear2"].bias.contiguous()    # (N2,)

        x_contig = x.contiguous()

        # Step 1: y1 = x @ W1.T + b1, shape (M, N1) = (64, 256)
        y1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 16, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_bias_no_dot[grid1](x_contig, W1, b1, y1, M, N1, K,
                                 BM=BM, BN=BN, BK=BK)

        # Step 2: y2 = log2(abs(y1) + 1e-6), shape (M, N1)
        y2 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        total_elems = M * N1
        BLOCK_SIZE = 256
        grid2 = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _log2_abs_kernel[grid2](y1, y2, total_elems, BLOCK_SIZE=BLOCK_SIZE)

        # Step 3: y3 = y2 @ W2.T + b2, shape (M, N2) = (64, 256)
        y3 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2, BN2, BK2 = 16, 16, 32
        grid3 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_bias_no_dot[grid3](y2, W2, b2, y3, M, N2, K2,
                                 BM=BM2, BN=BN2, BK=BK2)

        return y3

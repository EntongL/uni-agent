import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_outer(A, B, Bias, C,
                     M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr):
    # A: (M, K) row-major, B: (K, N) row-major -> C = A @ B + Bias, C: (M, N)
    # Outer-product form: loop over k, for each k do outer product of A[:,k] and B[k,:]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(K):
        # Load column k of A: (BM,)
        a_col = tl.load(A + offs_m * K + k)  # (BM,)
        # Load row k of B: (BN,)
        b_row = tl.load(B + k * N + offs_n)  # (BN,)
        # Outer product: (BM, 1) * (1, BN) -> (BM, BN)
        acc += a_col[:, None] * b_row[None, :]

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

        # Transpose weights to get (K, N) layout
        W1_t = self.module_dict["linear1"].weight.t().contiguous()  # (K, N1) = (128, 256)
        b1 = self.module_dict["linear1"].bias.contiguous()          # (N1,)
        W2_t = self.module_dict["linear2"].weight.t().contiguous()  # (K2, N2) = (256, 256)
        b2 = self.module_dict["linear2"].bias.contiguous()          # (N2,)

        x_contig = x.contiguous()

        # Step 1: y1 = x @ W1_t + b1, shape (M, N1) = (64, 256)
        y1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM, BN = 32, 32
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_bias_outer[grid1](x_contig, W1_t, b1, y1, M, N1, K,
                                BM=BM, BN=BN)

        # Step 2: y2 = log2(abs(y1) + 1e-6), shape (M, N1)
        y2 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        total_elems = M * N1
        BLOCK_SIZE = 256
        grid2 = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _log2_abs_kernel[grid2](y1, y2, total_elems, BLOCK_SIZE=BLOCK_SIZE)

        # Step 3: y3 = y2 @ W2_t + b2, shape (M, N2) = (64, 256)
        y3 = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BM2, BN2 = 32, 32
        grid3 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_bias_outer[grid3](y2, W2_t, b2, y3, M, N2, K2,
                                BM=BM2, BN=BN2)

        return y3

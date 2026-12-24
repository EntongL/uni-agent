import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_scalar_k_kernel(A, W, B, C,
                          M, N, K,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Each program computes a (BLOCK_M, BLOCK_N) tile of C
    # C[i,j] = sum_k A[i,k] * W[j,k] + B[j]
    # Uses scalar K loop for full float32 precision (no TF32)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    # Scalar K loop: full float32 precision
    for k in tl.range(0, K):
        a_col = tl.load(A + offs_m * K + k, mask=mask_m, other=0.0)  # (BLOCK_M,)
        w_col = tl.load(W + offs_n * K + k, mask=mask_n, other=0.0)  # (BLOCK_N,)
        acc += a_col[:, None] * w_col[None, :]

    # Add bias
    b_tile = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += b_tile[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _log2_abs_kernel(X, OUT, total_elems,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features), "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        K1 = self.in_features
        N1 = self.out_features
        K2 = self.out_features
        N2 = self.out_features

        W1 = self.module_dict["linear1"].weight  # (N1, K1)
        b1 = self.module_dict["linear1"].bias    # (N1,)
        W2 = self.module_dict["linear2"].weight  # (N2, K2)
        b2 = self.module_dict["linear2"].bias    # (N2,)

        x = x.contiguous()
        W1c = W1.contiguous()
        W2c = W2.contiguous()

        # GEMM1: (M, K1) @ (N1, K1)^T + b1 -> (M, N1)
        inter1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BLOCK_M1 = 16
        BLOCK_N1 = 16
        grid1 = (triton.cdiv(M, BLOCK_M1), triton.cdiv(N1, BLOCK_N1))
        _gemm_scalar_k_kernel[grid1](x, W1c, b1, inter1, M, N1, K1,
                                     BLOCK_M=BLOCK_M1, BLOCK_N=BLOCK_N1)

        # Elementwise: log2(abs(x) + 1e-6)
        inter2 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        total = M * N1
        BLOCK_E = 1024
        grid_e = (triton.cdiv(total, BLOCK_E),)
        _log2_abs_kernel[grid_e](inter1, inter2, total, BLOCK_SIZE=BLOCK_E)

        # GEMM2: (M, K2) @ (N2, K2)^T + b2 -> (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BLOCK_M2 = 16
        BLOCK_N2 = 16
        grid2 = (triton.cdiv(M, BLOCK_M2), triton.cdiv(N2, BLOCK_N2))
        _gemm_scalar_k_kernel[grid2](inter2, W2c, b2, out, M, N2, K2,
                                     BLOCK_M=BLOCK_M2, BLOCK_N=BLOCK_N2)

        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_no_dot(A, B_mat, Bias, C,
                 M, N, K: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # C = A @ B_mat^T + Bias
    # A: (M, K), B_mat: (N, K), Bias: (N,), C: (M, N)
    # Avoids tl.dot, uses broadcast+sum for full FP32 precision
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        # a: (BM, BK)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        # b: (BK, BN) -- B_mat is (N, K), we want B_mat[n, k] transposed
        b = tl.load(B_mat + offs_n[None, :] * K + offs_k[:, None],
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        # acc += a @ b via: sum_k a[m,k] * b[k,n]
        # a: (BM, BK), b: (BK, BN)
        # Expand: a[:, :, None] * b[None, :, :] -> (BM, BK, BN), sum axis=1
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias = tl.load(Bias + offs_n, mask=(offs_n < N), other=0.0)
    acc += bias[None, :]

    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc, mask=c_mask)


@triton.jit
def _act_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = torch.nn.ModuleDict(
            {"linear1": torch.nn.Linear(in_features, out_features),
             "linear2": torch.nn.Linear(out_features, out_features)}
        )

    def forward(self, x):
        M, K = x.shape
        N1 = self.module_dict["linear1"].out_features
        N2 = self.module_dict["linear2"].out_features

        W1 = self.module_dict["linear1"].weight.contiguous()
        b1 = self.module_dict["linear1"].bias.contiguous()
        W2 = self.module_dict["linear2"].weight.contiguous()
        b2 = self.module_dict["linear2"].bias.contiguous()
        x = x.contiguous()

        y1_buf = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        y1_act_buf = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Small tiles to avoid UB overflow: BM*BK*BN intermediate
        BM, BN, BK = 16, 16, 16
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_no_dot[grid1](x, W1, b1, y1_buf, M, N1, K=K, BM=BM, BN=BN, BK=BK)

        total = M * N1
        BS = 512
        grid_act = (triton.cdiv(total, BS),)
        _act_kernel[grid_act](y1_buf, y1_act_buf, total, BLOCK_SIZE=BS)

        BM2, BN2, BK2 = 16, 16, 16
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm_no_dot[grid2](y1_act_buf, W2, b2, out, M, N2, N1=N1, BM=BM2, BN=BN2, BK=BK2)

        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _linear1_kernel(X, W1, B1, Y1,
                    M, N1, K: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y1 = X @ W1^T + B1
    # X: (M, K), W1: (N1, K), B1: (N1,), Y1: (M, N1)
    # Use tl.dot for GEMM
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        x_tile = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                         mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        w1_tile = tl.load(W1 + offs_n[None, :] * K + offs_k[:, None],
                          mask=(offs_k[:, None] < K) & (offs_n[None, :] < N1), other=0.0)
        acc = tl.dot(x_tile, w1_tile, acc)

    b1_tile = tl.load(B1 + offs_n, mask=(offs_n < N1), other=0.0)
    acc += b1_tile[None, :]

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N1)
    tl.store(Y1 + offs_m[:, None] * N1 + offs_n[None, :], acc, mask=mask)


@triton.jit
def _act_kernel(Y1, Y1_ACT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(Y1 + offs, mask=mask)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Y1_ACT + offs, y, mask=mask)


@triton.jit
def _linear2_kernel(Y1_ACT, W2, B2, Out,
                    M, N2, N1: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Out = Y1_ACT @ W2^T + B2
    # Y1_ACT: (M, N1), W2: (N2, N1), B2: (N2,), Out: (M, N2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=Y1_ACT.dtype.element_ty)
    for k_start in range(0, N1, BK):
        offs_k = k_start + tl.arange(0, BK)
        a_tile = tl.load(Y1_ACT + offs_m[:, None] * N1 + offs_k[None, :],
                         mask=(offs_m[:, None] < M) & (offs_k[None, :] < N1), other=0.0)
        w2_tile = tl.load(W2 + offs_n[None, :] * N1 + offs_k[:, None],
                          mask=(offs_k[:, None] < N1) & (offs_n[None, :] < N2), other=0.0)
        acc = tl.dot(a_tile, w2_tile, acc)

    b2_tile = tl.load(B2 + offs_n, mask=(offs_n < N2), other=0.0)
    acc += b2_tile[None, :]

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N2)
    tl.store(Out + offs_m[:, None] * N2 + offs_n[None, :], acc, mask=mask)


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

        BM, BN, BK = 64, 64, 128
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _linear1_kernel[grid1](x, W1, b1, y1_buf, M, N1, K=K, BM=BM, BN=BN, BK=BK)

        total = M * N1
        BS = 1024
        grid_act = (triton.cdiv(total, BS),)
        _act_kernel[grid_act](y1_buf, y1_act_buf, total, BLOCK_SIZE=BS)

        BM2, BN2, BK2 = 64, 64, 256
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _linear2_kernel[grid2](y1_act_buf, W2, b2, out, M, N2, N1=N1, BM=BM2, BN=BN2, BK=BK2)

        return out

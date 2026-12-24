import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _linear_kernel(X, W, B, Out,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        current_k = k + offs_k
        x_tile = tl.load(X + offs_m[:, None] * K + current_k[None, :])
        w_tile = tl.load(W + offs_n[None, :] * K + current_k[:, None])
        acc += tl.dot(x_tile, w_tile, input_precision="ieee")

    bias = tl.load(B + offs_n)
    acc = acc + bias[None, :]

    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


@triton.jit
def _log2_abs_kernel(X, Out, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    res = tl.log2(tl.abs(x) + 1e-6)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features),
             "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N1 = self.out_features
        K2 = self.out_features
        N2 = self.out_features

        W1 = self.module_dict["linear1"].weight
        b1 = self.module_dict["linear1"].bias
        W2 = self.module_dict["linear2"].weight
        b2 = self.module_dict["linear2"].bias

        x_c = x.contiguous()
        W1_c = W1.contiguous()
        W2_c = W2.contiguous()

        inter = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        inter_log = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM1, BN1, BK1 = 64, 64, 64
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _linear_kernel[grid1](x_c, W1_c, b1, inter, M, N1, K,
                              BLOCK_M=BM1, BLOCK_N=BN1, BLOCK_K=BK1)

        numel = M * N1
        BS_EW = 1024
        grid_ew = (triton.cdiv(numel, BS_EW),)
        _log2_abs_kernel[grid_ew](inter, inter_log, numel, BLOCK_SIZE=BS_EW)

        BM2, BN2, BK2 = 64, 64, 64
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _linear_kernel[grid2](inter_log, W2_c, b2, out, M, N2, K2,
                              BLOCK_M=BM2, BLOCK_N=BN2, BLOCK_K=BK2)

        return out

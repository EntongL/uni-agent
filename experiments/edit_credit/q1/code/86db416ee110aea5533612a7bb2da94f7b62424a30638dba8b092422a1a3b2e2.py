import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log2_abs_fused_kernel(X1, W1, B1, W2, B2, OUT,
                           M, N1, K2, N2,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Fused kernel: computes log2(abs(linear1(x)) + 1e-6) then linear2
    # But we need linear1 result first, so this is just the elementwise + second GEMM
    # Actually let's just do the elementwise log2(abs()) here
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N1

    # Load intermediate result from linear1
    inter_ptrs = X1 + offs_m[:, None] * N1 + offs_n[None, :]
    inter = tl.load(inter_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    # Apply log2(abs(x) + 1e-6)
    act = tl.log2(tl.abs(inter) + 1e-6)

    # Store activated result
    out_ptrs = OUT + offs_m[:, None] * N1 + offs_n[None, :]
    tl.store(out_ptrs, act, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _elementwise_log2abs(X, OUT, numel_m, numel_n,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = (offs_m[:, None] < numel_m) & (offs_n[None, :] < numel_n)

    x = tl.load(X + offs_m[:, None] * numel_n + offs_n[None, :], mask=mask, other=0.0)
    y = tl.log2(tl.abs(x) + 1e-6)
    tl.store(OUT + offs_m[:, None] * numel_n + offs_n[None, :], y, mask=mask)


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
        N1 = self.out_features
        N2 = self.out_features

        # Use F.linear for GEMM (matches reference precision exactly)
        lin1_out = F.linear(x, self.module_dict["linear1"].weight, self.module_dict["linear1"].bias)

        # Triton kernel for elementwise log2(abs(x) + 1e-6)
        act_out = torch.empty_like(lin1_out)
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N1, BLOCK_N))
        _elementwise_log2abs[grid](lin1_out, act_out, M, N1,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # Second linear
        result = F.linear(act_out, self.module_dict["linear2"].weight, self.module_dict["linear2"].bias)

        return result

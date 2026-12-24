import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(
    A_ptr, W_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Compute C = A @ W^T + B   (A: MxK, W: NxK, B: N, C: MxN)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_am = pid_m * BM + tl.arange(0, BM)
    offs_bn = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = A_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    w_ptrs = W_ptr + (offs_bn[None, :] * stride_wn + offs_k[:, None] * stride_wk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=(offs_k[None, :] < K - k * BK), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_k[:, None] < K - k * BK), other=0.0)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK * stride_ak
        w_ptrs += BK * stride_wk

    acc = acc + tl.load(B_ptr + offs_bn, mask=offs_bn < N, other=0.0)[None, :].to(tl.float32)

    offs_cm = offs_am
    offs_cn = offs_bn
    c_ptrs = C_ptr + (offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=c_mask)


@triton.jit
def _bn_act_kernel(
    X_ptr, Mean_ptr, Var_ptr, Gamma_ptr, Beta_ptr, Out_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    # Row-wise BatchNorm (per-feature, across the batch, using running stats)
    # followed by GELU then ReLU. Each program handles one row and loops over
    # feature tiles. eps must match the module's batch_norm.eps.
    pid = tl.program_id(0)
    row = pid
    row_base = X_ptr + row * N
    out_base = Out_ptr + row * N

    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.load(Var_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gamma = tl.load(Gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        beta = tl.load(Beta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inv_std = 1.0 / tl.sqrt(var + eps)
        xn = (x - mean) * inv_std
        y = gamma * xn + beta
        # GELU (tanh approximation)
        inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
        gelu = 0.5 * y * (1.0 + tl.math.tanh(inner))
        out = tl.maximum(gelu, 0.0)
        tl.store(out_base + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Mirror the reference's parameter layout so state_dict matches.
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        W = self.gemm.weight            # (N, K)
        B = self.gemm.bias              # (N,)
        C = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_kernel[grid](
            x, W, B, C,
            M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            C.stride(0), C.stride(1),
            BM=BM, BN=BN, BK=BK,
        )

        mean = self.batch_norm.running_mean
        var = self.batch_norm.running_var
        gamma = self.batch_norm.weight
        beta = self.batch_norm.bias
        eps = self.batch_norm.eps

        out = torch.empty_like(C)
        BLOCK_SIZE = 1024
        grid2 = (M,)
        _bn_act_kernel[grid2](
            C, mean, var, gamma, beta, out,
            N, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

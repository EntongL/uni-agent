import torch
import torch.nn as nn
import triton
import triton.language as tl


# DIAGNOSTIC (single GEMM): out = clamp( X @ W2^T + b2 ).
#   X : (M, K2) row-major activations (the raw input x)
#   W2: (N2, K2) row-major  (nn.Linear "linear2" weight, in_features x out_features)
#   b2: (N2,)
#   out[m, n] = sum_k X[m, k] * W2[n, k] + b2[n], clamped to [min, max].
# Standard NPU tl.dot (A = x (BM,BK), B = W2 (BN,BK), reduce over K via trans).
@triton.jit
def _diag_gemm_clamp_kernel(
    X_ptr, W_ptr, B_ptr, C_ptr,
    M, N, K,
    clamp_min, clamp_max,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        xk = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        wk = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(xk, tl.trans(wk), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    b = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = x.contiguous()
        dtype = x.dtype
        lin2 = self.module_dict["linear2"]
        w2 = lin2.weight.contiguous()  # (in_features, out_features)
        b2 = lin2.bias.contiguous()

        M = x.shape[0]
        K2 = w2.shape[1]  # out_features
        N2 = w2.shape[0]  # in_features

        out = torch.empty((M, N2), device=x.device, dtype=dtype)
        BM = BN = 64
        BK = 32
        _diag_gemm_clamp_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            x, w2, b2, out, M, N2, K2,
            self.clamp_min, self.clamp_max,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out

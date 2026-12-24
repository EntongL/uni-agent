import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_kernel(A, W, BIAS, C,
                      M, N, K,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # C[m, n] = sum_k A[m, k] * W[n, k] + BIAS[n]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in tl.range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)       # (BLOCK_M, BLOCK_K)
        w = tl.load(w_ptrs)       # (BLOCK_K, BLOCK_N)
        acc += tl.dot(a, w)       # 2-arg dot, then add to acc
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # Add bias
    bias_vals = tl.load(BIAS + offs_n)  # (BLOCK_N,)
    acc += bias_vals[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _log2_abs_kernel(X, OUT, total_elems,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    vals = tl.load(X + offs, mask=mask)
    res = tl.log2(tl.abs(vals) + 1e-6)
    tl.store(OUT + offs, res, mask=mask)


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
        M, K = x.shape  # 64, 128
        N1 = self.out_features  # 256
        K2 = self.out_features  # 256
        N2 = self.out_features  # 256

        W1 = self.module_dict["linear1"].weight.contiguous()  # (256, 128)
        b1 = self.module_dict["linear1"].bias.contiguous()    # (256,)
        W2 = self.module_dict["linear2"].weight.contiguous()  # (256, 256)
        b2 = self.module_dict["linear2"].bias.contiguous()    # (256,)

        x_c = x.contiguous()

        # Step 1: h1 = x @ W1.T + b1
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 16, 16
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N1, BN))
        _gemm_bias_kernel[grid1](x_c, W1, b1, h1, M, N1, K,
                                 BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        # Step 2: h1_act = log2(abs(h1) + 1e-6)
        h1_act = torch.empty_like(h1)
        total = M * N1
        BSZ = 1024
        _log2_abs_kernel[(triton.cdiv(total, BSZ),)](h1, h1_act, total, BLOCK_SIZE=BSZ)

        # Step 3: out = h1_act @ W2.T + b2
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _gemm_bias_kernel[grid2](h1_act, W2, b2, out, M, N2, K2,
                                 BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

        return out

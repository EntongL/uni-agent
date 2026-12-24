import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(A, B, C, bias,
                   M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # B is (N, K) stored as weight (out_features, in_features), we compute A @ B.T
    # So B[i, j] means weight[j, i] for output j, input i
    # C[m, n] = sum_k A[m, k] * W[n, k] + bias[n]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    for _ in tl.range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    bias_vals = tl.load(bias + offs_n)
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
            {"linear1": nn.Linear(in_features, out_features), "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N1 = self.out_features  # linear1 out
        K2 = self.out_features  # linear2 in
        N2 = self.out_features  # linear2 out

        W1 = self.module_dict["linear1"].weight  # (N1, K)
        b1 = self.module_dict["linear1"].bias    # (N1,)
        W2 = self.module_dict["linear2"].weight  # (N2, K2)
        b2 = self.module_dict["linear2"].bias    # (N2,)

        x_contig = x.contiguous()
        W1_contig = W1.contiguous()
        W2_contig = W2.contiguous()

        # Step 1: h1 = x @ W1.T + b1, shape (M, N1)
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid1 = (triton.cdiv(M, BLOCK_M), triton.cdiv(N1, BLOCK_N))
        _matmul_kernel[grid1](x_contig, W1_contig, h1, b1,
                              M, N1, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        # Step 2: h1 = log2(abs(h1) + 1e-6)
        h1_log = torch.empty_like(h1)
        total_elems = M * N1
        BLOCK_SZ = 256
        grid_log = (triton.cdiv(total_elems, BLOCK_SZ),)
        _log2_abs_kernel[grid_log](h1, h1_log, total_elems, BLOCK_SIZE=BLOCK_SZ)

        # Step 3: out = h1_log @ W2.T + b2, shape (M, N2)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        grid2 = (triton.cdiv(M, BLOCK_M), triton.cdiv(N2, BLOCK_N))
        _matmul_kernel[grid2](h1_log, W2_contig, out, b2,
                              M, N2, K2,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return out

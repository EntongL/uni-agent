import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_seq_kernel(A, W, BIAS, C,
                       M, N, K,
                       BN: tl.constexpr):
    # C[m, n] = sum_k A[m, k] * W[n, k] + BIAS[n]
    # Sequential accumulation over k for exact float32 matching
    # Grid: (M, cdiv(N, BN))
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.range(0, K):
        a_val = tl.load(A + pid_m * K + k)  # scalar fp32
        w_vals = tl.load(W + offs_n * K + k)  # (BN,)
        acc += a_val * w_vals

    bias_vals = tl.load(BIAS + offs_n)
    acc += bias_vals

    tl.store(C + pid_m * N + offs_n, acc)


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
        M, K = x.shape  # 64, 128
        N1 = self.out_features  # 256
        K2 = self.out_features  # 256
        N2 = self.out_features  # 256

        W1 = self.module_dict["linear1"].weight.contiguous()  # (256, 128)
        b1 = self.module_dict["linear1"].bias  # (256,)
        W2 = self.module_dict["linear2"].weight.contiguous()  # (256, 256)
        b2 = self.module_dict["linear2"].bias  # (256,)

        x_contig = x.contiguous()  # (64, 128)

        # Step 1: h1 = x @ W1.T + b1, shape (64, 256)
        h1 = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        BN1 = 8
        grid1 = (M, triton.cdiv(N1, BN1))
        _linear_seq_kernel[grid1](x_contig, W1, b1, h1,
                                  M, N1, K,
                                  BN=BN1)

        # Step 2: h1_log = log2(abs(h1) + 1e-6)
        h1_log = torch.empty_like(h1)
        total_elems = M * N1
        BSZ = 1024
        grid_log = (triton.cdiv(total_elems, BSZ),)
        _log2_abs_kernel[grid_log](h1, h1_log, total_elems, BLOCK_SIZE=BSZ)

        # Step 3: out = h1_log @ W2.T + b2, shape (64, 256)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)
        BN2 = 8
        grid2 = (M, triton.cdiv(N2, BN2))
        _linear_seq_kernel[grid2](h1_log, W2, b2, out,
                                  M, N2, K2,
                                  BN=BN2)

        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_log2_linear_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, K1, N2, K2,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BK1: tl.constexpr, BK2: tl.constexpr,
):
    # Fused: out = Linear2(log2(abs(Linear1(x)) + 1e-6))
    # X: (M, K1), W1: (N1, K1), B1: (N1,)
    # W2: (N2, K2), B2: (N2,), OUT: (M, N2)
    # K2 == N1
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N2

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    offs_bk2 = tl.arange(0, BK2)
    offs_bk1 = tl.arange(0, BK1)

    for k2_start in range(0, K2, BK2):
        k2_offs = k2_start + offs_bk2
        k2_mask = k2_offs < K2

        # Compute intermediate tile: inter[m, bk2] = sum_{k1} X[m,k1] * W1[k2,m_k1] + B1[k2]
        # We need to accumulate over k1 dimension
        inter = tl.zeros((BLOCK_M, BK2), dtype=X.dtype.element_ty)

        for k1_start in range(0, K1, BK1):
            k1_offs = k1_start + offs_bk1
            k1_mask = k1_offs < K1

            # Load X tile: (BLOCK_M, BK1)
            x_ptrs = X + offs_m[:, None] * K1 + k1_offs[None, :]
            x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k1_mask[None, :], other=0.0)

            # Load W1 tile: W1[k2_offs, k1_offs] -> we want (BK1, BK2) for dot
            # W1 is (N1, K1), so W1[k2, k1] is at W1[k2 * K1 + k1]
            # We want w1_load[bk1_idx, bk2_idx] = W1[k2_start+bk2_idx, k1_start+bk1_idx]
            w1_ptrs = W1 + k2_offs[None, :] * K1 + k1_offs[:, None]
            w1_tile = tl.load(w1_ptrs, mask=k2_mask[None, :] & k1_mask[:, None], other=0.0)
            # w1_tile shape: (BK1, BK2)

            # inter += x_tile @ w1_tile : (BLOCK_M, BK1) @ (BK1, BK2) = (BLOCK_M, BK2)
            inter += tl.dot(x_tile, w1_tile)

        # Add bias B1
        b1_ptrs = B1 + k2_offs
        b1_tile = tl.load(b1_ptrs, mask=k2_mask, other=0.0)
        inter = inter + b1_tile[None, :]

        # Apply log2(abs(inter) + 1e-6)
        inter = tl.log2(tl.abs(inter) + 1e-6)

        # Load W2 tile: W2[offs_n, k2_offs] shape (BLOCK_N, BK2)
        w2_ptrs = W2 + offs_n[:, None] * K2 + k2_offs[None, :]
        w2_tile = tl.load(w2_ptrs, mask=n_mask[:, None] & k2_mask[None, :], other=0.0)
        # w2_tile: (BLOCK_N, BK2)

        # We need: acc[m, n] += sum_{k2} inter[m, k2] * W2[n, k2]
        # = inter (BLOCK_M, BK2) @ W2^T (BK2, BLOCK_N)
        w2_T = tl.trans(w2_tile)  # (BK2, BLOCK_N)
        acc += tl.dot(inter, w2_T)

    # Add B2
    b2_ptrs = B2 + offs_n
    b2_tile = tl.load(b2_ptrs, mask=n_mask, other=0.0)
    acc = acc + b2_tile[None, :]

    # Store
    out_ptrs = OUT + offs_m[:, None] * N2 + offs_n[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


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
        N2 = self.out_features
        K2 = N1

        W1 = self.module_dict["linear1"].weight.contiguous()
        b1 = self.module_dict["linear1"].bias.contiguous()
        W2 = self.module_dict["linear2"].weight.contiguous()
        b2 = self.module_dict["linear2"].bias.contiguous()

        x_contig = x.contiguous()
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 32
        BK1 = 32
        BK2 = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N2, BLOCK_N))
        _fused_linear_log2_linear_kernel[grid](
            x_contig, W1, b1, W2, b2, out,
            M, N1, K1, N2, K2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            BK1=BK1, BK2=BK2,
        )

        return out

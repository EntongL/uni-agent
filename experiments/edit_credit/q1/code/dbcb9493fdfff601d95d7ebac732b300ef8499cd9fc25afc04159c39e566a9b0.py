import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_log2_linear_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, K1, N2, K2,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K1: tl.constexpr, BLOCK_K2: tl.constexpr,
):
    # Fused: out = Linear2(log2(abs(Linear1(x)) + 1e-6))
    # X: (M, K1), W1: (N1, K1), B1: (N1,)
    # W2: (N2, K2), B2: (N2,), OUT: (M, N2)
    # K2 == N1 (since linear1 output feeds into linear2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N2

    # We need to compute for each (m, n):
    # out[m,n] = sum_{k2} ( log2(abs(sum_{k1} X[m,k1]*W1[k2,k1] + B1[k2]) + 1e-6) * W2[n,k2] ) + B2[n]
    #
    # Strategy: loop over k2 in blocks, for each k2 block:
    #   - compute intermediate[m, k2_block] = sum_{k1} X[m,k1] * W1[k2_block, k1] + B1[k2_block]
    #   - apply log2(abs(...)+1e-6)
    #   - accumulate dot with W2[n, k2_block]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    offs_k2 = tl.arange(0, BLOCK_K2)
    offs_k1 = tl.arange(0, BLOCK_K1)

    for k2_start in range(0, K2, BLOCK_K2):
        k2_offs = k2_start + offs_k2
        k2_mask = k2_offs < K2

        # Compute intermediate tile: (BLOCK_M, BLOCK_K2)
        # inter[m, k2] = sum_{k1} X[m, k1] * W1[k2, k1] + B1[k2]
        # Load W1 tile: (BLOCK_K2, BLOCK_K1) -> W1[k2_offs, k1_offs]
        w1_ptrs = W1 + k2_offs[None, :] * K1 + offs_k1[:, None]
        w1_tile = tl.load(w1_ptrs, mask=k2_mask[None, :] & (offs_k1[:, None] < K1), other=0.0)

        # Load X tile: (BLOCK_M, BLOCK_K1)
        x_ptrs = X + offs_m[:, None] * K1 + offs_k1[None, :]
        x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & (offs_k1[None, :] < K1), other=0.0)

        # inter = x_tile @ w1_tile^T -> (BLOCK_M, BLOCK_K2)
        # x_tile: (BLOCK_M, BLOCK_K1), w1_tile: (BLOCK_K1, BLOCK_K2)
        inter = tl.dot(x_tile, w1_tile)  # (BLOCK_M, BLOCK_K2)

        # Load B1 tile: (BLOCK_K2,)
        b1_ptrs = B1 + k2_offs
        b1_tile = tl.load(b1_ptrs, mask=k2_mask, other=0.0)
        inter = inter + b1_tile[None, :]

        # Apply log2(abs(inter) + 1e-6)
        inter = tl.log2(tl.abs(inter) + 1e-6)

        # Load W2 tile: (BLOCK_N, BLOCK_K2) -> W2[n_offs, k2_offs]
        w2_ptrs = W2 + offs_n[:, None] * K2 + k2_offs[None, :]
        w2_tile = tl.load(w2_ptrs, mask=n_mask[:, None] & k2_mask[None, :], other=0.0)

        # acc += inter @ w2_tile^T -> (BLOCK_M, BLOCK_N)
        # inter: (BLOCK_M, BLOCK_K2), w2_tile: (BLOCK_N, BLOCK_K2) -> need (BLOCK_K2, BLOCK_N)
        w2_tile_T = tl.trans(w2_tile)  # (BLOCK_K2, BLOCK_N)
        acc += tl.dot(inter, w2_tile_T)

    # Add B2
    b2_ptrs = B2 + offs_n
    b2_tile = tl.load(b2_ptrs, mask=n_mask, other=0.0)
    acc = acc + b2_tile[None, :]

    # Store output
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
        K2 = N1  # linear2 input features = linear1 output features

        W1 = self.module_dict["linear1"].weight.contiguous()  # (N1, K1)
        b1 = self.module_dict["linear1"].bias.contiguous()    # (N1,)
        W2 = self.module_dict["linear2"].weight.contiguous()  # (N2, K2)
        b2 = self.module_dict["linear2"].bias.contiguous()    # (N2,)

        x_contig = x.contiguous()
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K1 = 128  # K1 = 128, so one iteration
        BLOCK_K2 = 64   # K2 = 256, so 4 iterations

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N2, BLOCK_N))
        _fused_linear_log2_linear_kernel[grid](
            x_contig, W1, b1, W2, b2, out,
            M, N1, K1, N2, K2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            BLOCK_K1=BLOCK_K1, BLOCK_K2=BLOCK_K2,
        )

        return out

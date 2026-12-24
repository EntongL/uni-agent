import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_linear_tril(
    X, W1, B1, W2, B2, OUT,
    M, K1, N1, N2,
    DIAG,
    stride_xm, stride_xk,
    stride_w1n, stride_w1k,
    stride_w2n, stride_w2k,
    stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Fused: out = tril(relu(x @ W1^T + B1) @ W2^T + B2, DIAG)
    X:(M,K1) W1:(N1,K1) W2:(N2,N1) OUT:(M,N2)
    Each program computes one (BM x BN) tile of OUT.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)  # indices into N2 (output cols)
    offs_k1 = tl.arange(0, BK)  # for K1 dimension
    offs_n1 = tl.arange(0, BN)  # for N1 dimension (intermediate)

    # We need to compute: out[m, n2] = sum_n1( h[m, n1] * W2[n2, n1] ) + B2[n2]
    # where h[m, n1] = relu( sum_k1( X[m, k1] * W1[n1, k1] ) + B1[n1] )
    #
    # Strategy: loop over N1 in tiles of BN, and for each tile loop over K1 in tiles of BK.
    # This is a triple-nested loop which is complex. Instead, let's do two-phase:
    # Phase 1: compute h tile (BM x BN_n1) for all n1 chunks
    # Phase 2: accumulate out

    # Actually for small sizes (N1=128, K1=256, N2=64), let's just do:
    # Loop over n1 in steps of BN, within each step loop over k1 in steps of BK

    acc_out = tl.zeros((BM, BN), dtype=X.dtype.element_ty)

    # Loop over intermediate dimension N1
    for n1_base in range(0, N1, BN):
        offs_n1_cur = n1_base + tl.arange(0, BN)
        # Compute h_tile (BM x BN) = relu(X_tile @ W1_tile^T + B1_tile)
        h_acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
        for k1_base in range(0, K1, BK):
            offs_k1_cur = k1_base + tl.arange(0, BK)
            # Load X tile: (BM, BK)
            x_ptrs = X + (offs_m[:, None] * stride_xm + offs_k1_cur[None, :] * stride_xk)
            x_tile = tl.load(x_ptrs)
            # Load W1 tile: W1[n1, k1] -> we need (BK, BN) for dot with X(BM,BK)
            w1_ptrs = W1 + (offs_n1_cur[None, :] * stride_w1n + offs_k1_cur[:, None] * stride_w1k)
            w1_tile = tl.load(w1_ptrs)  # (BK, BN)
            h_acc = tl.dot(x_tile, w1_tile, h_acc)

        # Add bias and ReLU
        b1_tile = tl.load(B1 + offs_n1_cur)
        h_acc += b1_tile[None, :]
        h_acc = tl.maximum(h_acc, tl.zeros((), dtype=h_acc.dtype))

        # Now accumulate: out += h_tile @ W2_tile^T
        # W2[n2, n1] -> we need W2_tile^T which is (BN_n1, BN_n2) = (BN, BN)
        # W2_ptrs: for n2 in offs_n, n1 in offs_n1_cur
        # We need (BN_n1, BN_n2) matrix where element [i,j] = W2[offs_n[j], offs_n1_cur[i]]
        w2_ptrs = W2 + (offs_n[None, :] * stride_w2n + offs_n1_cur[:, None] * stride_w2k)
        w2_tile = tl.load(w2_ptrs)  # (BN_n1, BN_n2) = (BN, BN)
        acc_out = tl.dot(h_acc, w2_tile, acc_out)

    # Add B2 bias
    b2_tile = tl.load(B2 + offs_n)
    acc_out += b2_tile[None, :]

    # Apply tril mask: keep (m, n) if n <= m + DIAG
    tril_mask = (offs_n[None, :] - DIAG) <= offs_m[:, None]
    acc_out = tl.where(tril_mask, acc_out, tl.zeros((), dtype=acc_out.dtype))

    # Store
    out_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc_out)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2), nn.ReLU(), nn.Linear(num_features2, num_features3)
        )
        self.diagonal = diagonal
        self.nf1 = num_features1
        self.nf2 = num_features2
        self.nf3 = num_features3

    def forward(self, x):
        M = x.shape[0]
        K1 = self.nf1
        N1 = self.nf2
        N2 = self.nf3
        diag = self.diagonal

        w1 = self.sequential[0].weight  # (N1, K1)
        b1 = self.sequential[0].bias    # (N1,)
        w2 = self.sequential[2].weight  # (N2, N1)
        b2 = self.sequential[2].bias    # (N2,)

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM, BN, BK = 64, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _fused_linear_relu_linear_tril[grid](
            x, w1, b1, w2, b2, out,
            M, K1, N1, N2,
            diag,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            w2.stride(0), w2.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK,
        )

        return out

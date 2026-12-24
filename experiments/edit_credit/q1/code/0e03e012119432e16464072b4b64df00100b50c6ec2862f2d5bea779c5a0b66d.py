import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_tril_kernel(
    X, W1, B1, W2, B2, Out,
    M, N1, K1, N2, K2,
    diagonal,
    BM: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    # Each program computes a BM x BN2 tile of the output
    # We need to compute h = ReLU(X @ W1^T + B1) then out = h @ W2^T + B2, then tril
    # X: (M, K1), W1: (N1, K1), B1: (N1,)
    # W2: (N2, K2) where K2=N1, B2: (N2,)
    # Out: (M, N2)

    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n2 = pid_n2 * BN2 + tl.arange(0, BN2)

    # Compute h_tile = ReLU(X_tile @ W1^T + B1) for all N1 features
    # We need full h row for each m in our block to then multiply with W2
    # h[m, n1] = sum_k1 X[m, k1] * W1[n1, k1] + B1[n1]
    # Then out[m, n2] = sum_n1 h[m, n1] * W2[n2, n1] + B2[n2]

    # Load X tile: (BM, K1) - loop over K1 in BK1 chunks
    # Accumulate h: (BM, N1) - but N1 might be large, loop over N1 in BN1 chunks
    # Actually let's compute the full intermediate h for our BM rows

    # Step 1: Compute h for BM rows, all N1 columns
    # h_acc will be (BM, BN1) accumulated over N1/BN1 tiles
    # But we need full h to multiply with W2. Let's store h in shared/reg.
    # Since N1=128, BM=64, we can compute h in tiles and immediately use for W2 dot.

    # Better approach: compute out[m, n2] = sum_n1 ReLU(sum_k1 X[m,k1]*W1[n1,k1] + B1[n1]) * W2[n2,n1] + B2[n2]
    # This is a triple loop. Let's loop over n1 in chunks of BN1.

    acc_out = tl.zeros((BM, BN2), dtype=X.dtype.element_ty)

    for n1_start in range(0, N1, BN1):
        offs_n1 = n1_start + tl.arange(0, BN1)

        # Compute h_tile (BM, BN1) = ReLU(X @ W1_tile^T + B1_tile)
        h_acc = tl.zeros((BM, BN1), dtype=X.dtype.element_ty)
        for k1_start in range(0, K1, BK1):
            offs_k1 = k1_start + tl.arange(0, BK1)
            # X_tile: (BM, BK1)
            x_ptrs = X + (offs_m[:, None] * K1 + offs_k1[None, :])
            x_mask = (offs_m[:, None] < M) & (offs_k1[None, :] < K1)
            x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
            # W1_tile: (BN1, BK1) -> we need (BK1, BN1) for dot
            w1_ptrs = W1 + (offs_n1[None, :] * K1 + offs_k1[:, None])
            w1_mask = (offs_n1[None, :] < N1) & (offs_k1[:, None] < K1)
            w1_tile = tl.load(w1_ptrs, mask=w1_mask, other=0.0)
            h_acc = tl.dot(x_tile, w1_tile, h_acc)

        # Add bias and ReLU
        b1_ptrs = B1 + offs_n1
        b1_mask = offs_n1 < N1
        b1_tile = tl.load(b1_ptrs, mask=b1_mask, other=0.0)
        h_acc += b1_tile[None, :]
        h_acc = tl.maximum(h_acc, 0.0)

        # Now accumulate out: out += h_tile @ W2_tile^T
        # W2_tile: (BN2, BN1) -> need (BN1, BN2) for dot with h_acc (BM, BN1)
        # out[m, n2] += sum_n1 h[m, n1] * W2[n2, n1]
        w2_ptrs = W2 + (offs_n2[None, :] * K2 + offs_n1[:, None])
        w2_mask = (offs_n2[None, :] < N2) & (offs_n1[:, None] < K2)
        w2_tile = tl.load(w2_ptrs, mask=w2_mask, other=0.0)  # (BN1, BN2)
        acc_out = tl.dot(h_acc, w2_tile, acc_out)

    # Add B2 bias
    b2_ptrs = B2 + offs_n2
    b2_mask = offs_n2 < N2
    b2_tile = tl.load(b2_ptrs, mask=b2_mask, other=0.0)
    acc_out += b2_tile[None, :]

    # Apply tril: out[m, n2] = acc_out[m, n2] if n2 <= m + diagonal else 0
    tril_mask = (offs_n2[None, :] <= (offs_m[:, None] + diagonal))
    acc_out = tl.where(tril_mask, acc_out, 0.0)

    # Store
    out_ptrs = Out + (offs_m[:, None] * N2 + offs_n2[None, :])
    out_mask = (offs_m[:, None] < M) & (offs_n2[None, :] < N2)
    tl.store(out_ptrs, acc_out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2, num_features3, diagonal):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(num_features1, num_features2), nn.ReLU(), nn.Linear(num_features2, num_features3)
        )
        self.diagonal = diagonal
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.num_features3 = num_features3

    def forward(self, x):
        M, K1 = x.shape
        N1 = self.num_features2
        N2 = self.num_features3
        K2 = N1

        W1 = self.sequential[0].weight  # (N1, K1)
        B1 = self.sequential[0].bias    # (N1,)
        W2 = self.sequential[2].weight  # (N2, K2)
        B2 = self.sequential[2].bias    # (N2,)

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Choose block sizes
        BM = min(triton.next_power_of_2(M), 64)
        BN1 = min(triton.next_power_of_2(N1), 64)
        BK1 = min(triton.next_power_of_2(K1), 64)
        BN2 = min(triton.next_power_of_2(N2), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _fused_linear_relu_tril_kernel[grid](
            x, W1, B1, W2, B2, out,
            M, N1, K1, N2, K2,
            self.diagonal,
            BM=BM, BN1=BN1, BK1=BK1,
            BN2=BN2, BK2=BK1,
        )
        return out

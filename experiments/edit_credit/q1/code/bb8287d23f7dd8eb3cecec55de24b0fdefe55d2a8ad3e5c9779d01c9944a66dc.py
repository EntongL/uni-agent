import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_sequential_tril_kernel(
    X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Out_ptr,
    M, N3, K1,
    diagonal,
    BM: tl.constexpr, BN: tl.constexpr, BK1: tl.constexpr,
    N2: tl.constexpr,
):
    """Fused kernel: Out = tril(relu(X @ W1^T + b1) @ W2^T + b2, diagonal)
    X: (M, K1), W1: (N2, K1), B1: (N2,), W2: (N3, N2), B2: (N3,)
    Out: (M, N3)
    Each program computes a (BM, BN) tile of the final output.
    N2 must be a power of 2 for tl.arange.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn3 = pid_n * BN + tl.arange(0, BN)

    rkn2 = tl.arange(0, N2)  # N2 must be power of 2

    # Load b1: (N2,)
    b1_vals = tl.load(B1_ptr + rkn2)

    # Step 1: Compute hidden = relu(X[rm, :] @ W1^T + b1) for shape (BM, N2)
    # X is (BM, K1), W1 is (N2, K1)
    # hidden[rm, n2] = sum_k1 X[rm, k1] * W1[n2, k1] + b1[n2]
    hidden_acc = tl.zeros((BM, N2), dtype=X_ptr.dtype.element_ty)
    rk1 = tl.arange(0, BK1)
    X_ptrs = X_ptr + rm[:, None] * K1 + rk1[None, :]
    # W1T[k1, n2] = W1[n2, k1], so W1T_ptrs = W1_ptr + n2*K1 + k1
    W1T_ptrs = W1_ptr + rkn2[None, :] * K1 + rk1[:, None]  # (BK1, N2)

    for _ in range(0, K1, BK1):
        x_tile = tl.load(X_ptrs)  # (BM, BK1)
        w1t_tile = tl.load(W1T_ptrs)  # (BK1, N2)
        hidden_acc = tl.dot(x_tile, w1t_tile, hidden_acc)
        X_ptrs += BK1
        W1T_ptrs += BK1

    # Add bias and ReLU
    hidden_acc += b1_vals[None, :]
    hidden_acc = tl.maximum(hidden_acc, 0.0)

    # Step 2: out = hidden @ W2^T + b2
    # hidden is (BM, N2), W2 is (N3, N2)
    # out[rm, n3] = sum_n2 hidden[rm, n2] * W2[n3, n2] + b2[n3]
    # W2T[n2, n3] = W2[n3, n2] = W2_ptr + n3 * N2 + n2
    W2T_tile = tl.load(W2_ptr + rn3[None, :] * N2 + rkn2[:, None])  # (N2, BN)
    b2_vals = tl.load(B2_ptr + rn3)

    out_acc = tl.dot(hidden_acc, W2T_tile)  # (BM, BN)
    out_acc += b2_vals[None, :]

    # Step 3: Apply tril mask: Out[i,j] = 0 if j > i + diagonal
    tril_mask = (rn3[None, :] <= rm[:, None] + diagonal)
    out_acc = tl.where(tril_mask, out_acc, 0.0)

    # Store
    Out_ptrs = Out_ptr + rm[:, None] * N3 + rn3[None, :]
    tl.store(Out_ptrs, out_acc)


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
        W1 = self.sequential[0].weight  # (N2, K1)
        b1 = self.sequential[0].bias    # (N2,)
        W2 = self.sequential[2].weight  # (N3, N2)
        b2 = self.sequential[2].bias    # (N3,)

        M, K1 = x.shape
        N2 = self.num_features2
        N3 = self.num_features3

        x = x.contiguous()
        W1 = W1.contiguous()
        W2 = W2.contiguous()

        out = torch.empty((M, N3), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N3), 128)
        BK1 = min(triton.next_power_of_2(K1), 128)
        N2_cp = triton.next_power_of_2(N2)

        grid = (triton.cdiv(M, BM), triton.cdiv(N3, BN))
        _fused_sequential_tril_kernel[grid](
            x, W1, b1, W2, b2, out,
            M, N3, K1,
            self.diagonal,
            BM=BM, BN=BN, BK1=BK1,
            N2=N2_cp,
        )

        return out

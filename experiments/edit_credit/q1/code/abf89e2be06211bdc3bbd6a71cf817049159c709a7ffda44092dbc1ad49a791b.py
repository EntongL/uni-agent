import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K1, N1, N2,
    BM: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    """Fused: out = (softplus(x @ W1^T + b1)) @ W2^T + b2
    x: (M, K1), W1: (N1, K1), b1: (N1,)
    W2: (N2, N1), b2: (N2,)
    out: (M, N2)
    """
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn1 = tl.arange(0, BN1)
    rn2 = pid_n2 * BN2 + tl.arange(0, BN2)

    # === Stage 1: h = softplus(x @ W1^T + b1) ===
    # x: (M, K1), W1: (N1, K1)
    # We need x @ W1^T: (M, N1)
    # Pad K1 to BK1 (power of 2, >= 16 for tl.dot)
    rk1 = tl.arange(0, BK1)
    k1_mask = rk1 < K1

    # Load x tile: (BM, BK1)
    x_ptrs = x_ptr + rm[:, None] * K1 + rk1[None, :]
    x_mask = (rm[:, None] < M) & (k1_mask[None, :])
    x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Load W1 tile: (BN1, BK1) -- W1 is (N1, K1), stored row-major
    w1_ptrs = w1_ptr + rn1[:, None] * K1 + rk1[None, :]
    w1_mask = (rn1[:, None] < N1) & (k1_mask[None, :])
    w1_tile = tl.load(w1_ptrs, mask=w1_mask, other=0.0)  # (BN1, BK1)

    # h_raw = x @ W1^T: (BM, BN1)
    h_raw = tl.dot(x_tile, tl.trans(w1_tile))

    # Add bias
    b1_vals = tl.load(b1_ptr + rn1, mask=rn1 < N1, other=0.0)
    h_raw += b1_vals[None, :]

    # Softplus: log(1 + exp(x))
    h = tl.log(1.0 + tl.exp(h_raw))

    # === Stage 2: out = h @ W2^T + b2 ===
    # h: (BM, BN1), W2: (N2, N1)
    # We need h @ W2^T: (BM, N2)
    # W2 is (N2, N1), so W2^T is (N1, N2)
    # out[m, n2] = sum_n1 h[m, n1] * W2[n2, n1]

    # Load W2 tile for this n2 block: (BN2, BN1) -- W2 is (N2, N1)
    rk2 = tl.arange(0, BK2)
    w2_ptrs = w2_ptr + rn2[:, None] * N1 + rk2[None, :]
    w2_mask = (rn2[:, None] < N2) & (rk2[None, :] < N1)
    w2_tile = tl.load(w2_ptrs, mask=w2_mask, other=0.0)  # (BN2, BK2) where BK2=N1

    # out_tile = h @ W2^T: (BM, BN2)
    # h is (BM, BN1), w2_tile is (BN2, BK2=BN1)
    # We need sum over n1: h[m, n1] * w2[n2, n1]
    # = h @ w2^T
    out_tile = tl.dot(h, tl.trans(w2_tile))

    # Add bias
    b2_vals = tl.load(b2_ptr + rn2, mask=rn2 < N2, other=0.0)
    out_tile += b2_vals[None, :]

    # Store
    out_ptrs = out_ptr + rm[:, None] * N2 + rn2[None, :]
    out_mask = (rm[:, None] < M) & (rn2[None, :] < N2)
    tl.store(out_ptrs, out_tile, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size   # 3
        N1 = self.hidden_size  # 64
        N2 = self.output_size  # 10

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # BM: power of 2 >= M, min 16 for tl.dot
        BM = max(16, triton.next_power_of_2(M))
        # BN1 = N1 = 64 (already power of 2)
        BN1 = N1
        # BK1: power of 2 >= K1, min 16 for tl.dot
        BK1 = max(16, triton.next_power_of_2(K1))
        # BN2: power of 2 >= N2, min 16
        BN2 = max(16, triton.next_power_of_2(N2))
        # BK2 = N1 = 64 (the reduction dim for second GEMM)
        BK2 = N1

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _fused_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias,
            out,
            M, K1, N1, N2,
            BM=BM, BN1=BN1, BK1=BK1,
            BN2=BN2, BK2=BK2,
        )
        return out

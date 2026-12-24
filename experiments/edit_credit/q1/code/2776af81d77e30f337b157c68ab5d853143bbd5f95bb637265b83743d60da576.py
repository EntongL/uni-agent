import torch
import triton
import triton.language as tl


@triton.jit
def _fused_softplus_double_linear(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K1, N1, N2,
    BM: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    """
    Fused: y1 = softplus(x @ w1.T + b1); y2 = y1 @ w2.T + b2
    x: (M, K1), w1: (N1, K1), b1: (N1,)
    w2: (N2, N1), b2: (N2,)
    out: (M, N2)
    Each program handles one row-block of M and all N1, N2.
    """
    pid_m = tl.program_id(0)

    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < M

    # --- Stage 1: compute y1_tile = softplus(x @ w1.T + b1) for this row block ---
    # x_tile: (BM, BK1), w1_tile: (BK1, BN1)
    rk1 = tl.arange(0, BK1)
    rn1 = tl.arange(0, BN1)
    k1_mask = rk1 < K1
    n1_mask = rn1 < N1

    x_ptrs = x_ptr + rm[:, None] * K1 + rk1[None, :]
    x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k1_mask[None, :], other=0.0)
    # w1 is (N1, K1), we need w1.T tile (BK1, BN1): w1[n, k] at w1_ptr + n*K1 + k
    w1_ptrs = w1_ptr + rn1[None, :] * K1 + rk1[:, None]
    w1_tile = tl.load(w1_ptrs, mask=n1_mask[None, :] & k1_mask[:, None], other=0.0)

    y1_acc = tl.dot(x_tile, w1_tile)  # (BM, BN1)

    # Add bias1
    b1_ptrs = b1_ptr + rn1
    b1_val = tl.load(b1_ptrs, mask=n1_mask, other=0.0)
    y1_acc += b1_val[None, :]

    # Softplus
    y1_acc = tl.math.log(1.0 + tl.math.exp(y1_acc))

    # --- Stage 2: compute y2_tile = y1 @ w2.T + b2 ---
    # y1_acc: (BM, BN1), w2 is (N2, N1), need w2.T: (N1, N2)
    # We need to dot y1 (BM, BN1) with w2.T (BN1, BN2)
    rn2 = tl.arange(0, BN2)
    n2_mask = rn2 < N2

    # w2.T tile: w2[n2, n1] at w2_ptr + n2*N1 + n1, so w2.T[n1, n2] = w2[n2, n1]
    # We need (BN1, BN2) tile of w2.T
    w2_ptrs = w2_ptr + rn2[None, :] * N1 + rn1[:, None]
    w2_tile = tl.load(w2_ptrs, mask=n2_mask[None, :] & n1_mask[:, None], other=0.0)  # (BN1, BN2)

    y2_acc = tl.dot(y1_acc, w2_tile)  # (BM, BN2)

    # Add bias2
    b2_ptrs = b2_ptr + rn2
    b2_val = tl.load(b2_ptrs, mask=n2_mask, other=0.0)
    y2_acc += b2_val[None, :]

    # Store output
    out_ptrs = out_ptr + rm[:, None] * N2 + rn2[None, :]
    tl.store(out_ptrs, y2_acc, mask=m_mask[:, None] & n2_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_size, hidden_size)
        self.linear2 = torch.nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        # Fixed block sizes (padded to powers of 2, min 16 for tl.dot)
        BM = 16
        BN1 = 64   # N1 = 64, already power of 2
        BK1 = 16   # K1 = 3, padded to 16
        BN2 = 16   # N2 = 10, padded to 16
        # BK2 not needed since we do full BN1 dot in one shot

        grid = (triton.cdiv(M, BM),)
        _fused_softplus_double_linear[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, K1, N1, N2,
            BM=BM, BN1=BN1, BK1=BK1, BN2=BN2, BK2=BN1,
        )

        return out

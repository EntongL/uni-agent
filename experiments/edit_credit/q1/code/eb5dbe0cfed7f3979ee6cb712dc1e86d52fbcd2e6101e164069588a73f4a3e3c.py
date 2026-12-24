import torch
import triton
import triton.language as tl


@triton.jit
def _fused_softplus_double_linear(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K1, N1, N2,
    BM: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    BN2: tl.constexpr,
):
    """
    Fused: y1 = softplus(x @ w1.T + b1); y2 = y1 @ w2.T + b2
    x: (M, K1), w1: (N1, K1), b1: (N1,)
    w2: (N2, N1), b2: (N2,)
    out: (M, N2)
    Single program per row-block.
    """
    pid_m = tl.program_id(0)

    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < M

    # --- Stage 1: y1 = softplus(x @ w1.T + b1) ---
    rk1 = tl.arange(0, BK1)
    rn1 = tl.arange(0, BN1)
    k1_mask = rk1 < K1
    n1_mask = rn1 < N1

    # x_tile: (BM, BK1)
    x_ptrs = x_ptr + rm[:, None] * K1 + rk1[None, :]
    x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k1_mask[None, :], other=0.0)
    # w1_t_tile: (BK1, BN1) -- w1[n,k] is at w1_ptr + n*K1 + k
    w1_ptrs = w1_ptr + rn1[None, :] * K1 + rk1[:, None]
    w1_t_tile = tl.load(w1_ptrs, mask=n1_mask[None, :] & k1_mask[:, None], other=0.0)

    # Manual matmul via broadcast: sum over BK1
    prod = x_tile[:, :, None] * w1_t_tile[None, :, :]  # (BM, BK1, BN1)
    y1_raw = tl.sum(prod, axis=1)  # (BM, BN1)

    # Add bias1
    b1_val = tl.load(b1_ptr + rn1, mask=n1_mask, other=0.0)
    y1_raw += b1_val[None, :]

    # Softplus: ln(1 + exp(x))
    y1_act = tl.math.log(1.0 + tl.math.exp(y1_raw))

    # --- Stage 2: y2 = y1 @ w2.T + b2 ---
    rn2 = tl.arange(0, BN2)
    n2_mask = rn2 < N2

    # w2_tile: (BN2, BN1) -- w2[n2, n1] at w2_ptr + n2*N1 + n1
    w2_ptrs = w2_ptr + rn2[:, None] * N1 + rn1[None, :]
    w2_tile = tl.load(w2_ptrs, mask=n2_mask[:, None] & n1_mask[None, :], other=0.0)

    # y2[rm, rn2] = sum_rn1 y1_act[rm, rn1] * w2_tile[rn2, rn1]
    prod2 = y1_act[:, None, :] * w2_tile[None, :, :]  # (BM, BN2, BN1)
    y2_acc = tl.sum(prod2, axis=2)  # (BM, BN2)

    # Add bias2
    b2_val = tl.load(b2_ptr + rn2, mask=n2_mask, other=0.0)
    y2_acc += b2_val[None, :]

    # Store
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

        BM = 16
        BN1 = 64
        BK1 = 4
        BN2 = 16

        grid = (triton.cdiv(M, BM),)
        _fused_softplus_double_linear[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias, out,
            M, K1, N1, N2,
            BM=BM, BN1=BN1, BK1=BK1, BN2=BN2,
        )

        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _full_fused_kernel(
    X, W1, B1, W2, B2, OUT,
    M, K1, N1, N2,
    BK1: tl.constexpr, BN1: tl.constexpr, BN2: tl.constexpr,
):
    # X: (M, K1), W1: (N1, K1), B1: (N1,)
    # W2: (N2, N1), B2: (N2,)
    # OUT: (M, N2)
    # Each program handles one output row m
    pid_m = tl.program_id(0)

    rm = pid_m
    rk1 = tl.arange(0, BK1)
    rn1 = tl.arange(0, BN1)
    rn2 = tl.arange(0, BN2)

    mask_k1 = rk1 < K1
    mask_n2 = rn2 < N2

    # Load X row: (BK1,) with padding
    x_row = tl.load(X + rm * K1 + rk1, mask=mask_k1, other=0.0)  # (BK1,)

    # Load W1: (BN1, BK1) with padding on K1
    w1_tile = tl.load(W1 + rn1[:, None] * K1 + rk1[None, :],
                      mask=(rn1[:, None] < N1) & (rk1[None, :] < K1), other=0.0)  # (BN1, BK1)

    # h_raw[n1] = sum_k1 X[m,k1] * W1[n1,k1] + B1[n1]
    h_raw = tl.sum(x_row[None, :] * w1_tile, axis=1)  # (BN1,)

    b1_vals = tl.load(B1 + rn1, mask=rn1 < N1, other=0.0)  # (BN1,)
    h_raw = h_raw + b1_vals

    # softplus
    h = tl.log(1.0 + tl.exp(h_raw))  # (BN1,)

    # Load W2: (BN2, BN1) with masking on N2
    w2_tile = tl.load(W2 + rn2[:, None] * N1 + rn1[None, :],
                      mask=(rn2[:, None] < N2) & (rn1[None, :] < N1), other=0.0)  # (BN2, BN1)

    # out[n2] = sum_n1 h[n1] * W2[n2, n1] + B2[n2]
    out_row = tl.sum(h[None, :] * w2_tile, axis=1)  # (BN2,)

    b2_vals = tl.load(B2 + rn2, mask=mask_n2, other=0.0)  # (BN2,)
    out_row = out_row + b2_vals

    # Store with mask
    tl.store(OUT + rm * N2 + rn2, out_row, mask=mask_n2)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M, K1 = x.shape[0], self.input_size
        N1 = self.hidden_size
        N2 = self.output_size

        OUT = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BK1 = triton.next_power_of_2(K1)   # 4
        BN1 = triton.next_power_of_2(N1)   # 64
        BN2 = triton.next_power_of_2(N2)   # 16

        grid = (M,)
        _full_fused_kernel[grid](
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias,
            OUT,
            M, K1, N1, N2,
            BK1=BK1, BN1=BN1, BN2=BN2,
        )
        return OUT

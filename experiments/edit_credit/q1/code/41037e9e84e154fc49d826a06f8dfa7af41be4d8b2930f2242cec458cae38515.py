import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_attn_kernel(
    x_ptr,   # input  (B, H) fp32
    o_ptr,   # output (B, H) fp32
    scaling_factor,
    H: tl.constexpr,
):
    # Each program computes the self-attention output for one batch row.
    # Q == K == V == row of X (length H).  O = softmax(X @ X^T * scale) @ X.
    #
    # Matmuls are expressed as broadcast products of two (H, H) tensors
    # (no tl.dot), and the two reductions over the head axis are 2-D sums
    # (axis=1).  softmax is numerically stable (max-shifted) over axis 1.
    row = tl.program_id(0)
    offs = tl.arange(0, H)

    x = tl.load(x_ptr + row * H + offs).to(tl.float32)   # (H,)
    X = x[:, None]                                       # (H, 1)
    xT = x[None, :]                                      # (1, H)

    # S[i, j] = sum_d X[i, d] * X[j, d] = (X * X^T) broadcast product, scaled.
    S = X * xT                                           # (H, H)
    S = S * scaling_factor

    # Softmax over the head (key) axis (axis=1), max-shifted for stability.
    mx = tl.max(S, axis=1)                               # (H, 1)
    e = tl.exp(S - mx)                                   # (H, H)
    P = e / tl.sum(e, axis=1)                            # (H, H)

    # O[i] = sum_j P[i, j] * X[j]  (broadcast product + 2-D sum over j).
    O = tl.sum(P * xT, axis=1)                           # (H,)

    tl.store(o_ptr + row * H + offs, O)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B = x.shape[0]
        H = x.shape[1]
        o = torch.empty_like(x)
        _sdpa_self_attn_kernel[(B,)](x, o, self.scaling_factor, H=H)
        return o

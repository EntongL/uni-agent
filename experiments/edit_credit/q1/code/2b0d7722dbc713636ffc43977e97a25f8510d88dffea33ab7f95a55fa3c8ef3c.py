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
    # Q == K == V == row of X.  O[i] = sum_j softmax_j(S[i,j]) * X[j]
    # with S = X @ X^T * scaling_factor and softmax over the head dim.
    row = tl.program_id(0)
    offs = tl.arange(0, H)

    x = tl.load(x_ptr + row * H + offs).to(tl.float32)

    # S[i, j] = sum_d X[i, d] * X[j, d]  ->  X @ X^T, then scale.
    S = tl.sum(x[:, None, :] * x[None, :, :], axis=2) * scaling_factor

    # Softmax over the head (key) dimension, numerically stable.
    mx = tl.max(S, axis=1)
    e = tl.exp(S - mx[:, None])
    P = e / tl.sum(e, axis=1)[:, None]

    # O[i] = sum_j P[i, j] * X[j].
    O = tl.sum(P[:, :, None] * x[None, :, :], axis=1)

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

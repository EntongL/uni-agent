import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    x_ptr, out_ptr,
    B, S, D,
    P,
    IS_P2: tl.constexpr,
    BB: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    # x shape (B, S, D) contiguous: x[b,s,d]
    # out shape (S, B, D): out[s,b,d] = x[b,s,d] / norm(s,d)
    # norm(s,d) = (sum_b |x[b,s,d]|^P)^(1/P)
    s0 = tl.program_id(0) * BLOCK_S
    d0 = tl.program_id(1) * BLOCK_D

    s = s0 + tl.arange(0, BLOCK_S)
    d = d0 + tl.arange(0, BLOCK_D)

    b = tl.arange(0, BB)
    bmask = b < B
    s_mask = s < S
    d_mask = d < D

    offs_x = b[:, None, None] * S * D + s[None, :, None] * D + d[None, None, :]
    mask = bmask[:, None, None] & s_mask[None, :, None] & d_mask[None, None, :]
    x_vals = tl.load(x_ptr + offs_x, mask=mask, other=0.0)

    if IS_P2:
        # ||.||_2 = sqrt(sum x^2); use x*x directly
        ss = tl.sum(x_vals * x_vals, axis=0)  # (BLOCK_S, BLOCK_D)
        norm = tl.sqrt(ss)
    else:
        # |x|^P = exp(P * log|x|), avoid pow operator
        a = tl.abs(x_vals)
        a = tl.where(a == 0.0, 1.0, a)
        term = tl.exp(P * tl.log(a))
        ss = tl.sum(term, axis=0)  # (BLOCK_S, BLOCK_D)
        norm = tl.exp(tl.log(ss) / P)
    norm = tl.where(norm == 0, 1.0, norm)

    out_vals = x_vals / norm[None, :, :]

    offs_out = s[None, :, None] * B * D + b[:, None, None] * D + d[None, None, :]
    tl.store(out_ptr + offs_out, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        p = self.p
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)

        IS_P2 = (float(p) == 2.0)
        BB = 32
        BLOCK_D = 32
        BLOCK_S = 32

        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(D, BLOCK_D))
        _transpose_normalize_kernel[grid](
            x, out, B, S, D, p,
            IS_P2=IS_P2, BB=BB, BLOCK_D=BLOCK_D, BLOCK_S=BLOCK_S,
        )
        return out

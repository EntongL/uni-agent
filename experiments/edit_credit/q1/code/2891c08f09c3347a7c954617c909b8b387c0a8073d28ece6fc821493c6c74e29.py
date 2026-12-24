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

    # gather x[b, s, d] for all b -> (B, BLOCK_S, BLOCK_D)
    b = tl.arange(0, B)
    x_vals = tl.load(x_ptr + b[:, None, None] * S * D
                     + s[None, :, None] * D
                     + d[None, None, :])

    # Lp norm along b
    abs_p = tl.abs(x_vals) ** P
    ss = tl.sum(abs_p, axis=0)  # (BLOCK_S, BLOCK_D)
    norm = tl.sqrt(ss) if P == 2 else ss ** (1.0 / P)
    norm = tl.where(norm == 0, 1.0, norm)

    out_vals = x_vals / norm[None, :, :]

    # store out[s, b, d]
    tl.store(out_ptr + s[None, :, None] * B * D
             + b[:, None, None] * D
             + d[None, None, :], out_vals)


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

        BLOCK_D = 32
        BLOCK_S = 32

        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(D, BLOCK_D))
        _transpose_normalize_kernel[grid](
            x, out, B, S, D, p,
            BLOCK_D=BLOCK_D, BLOCK_S=BLOCK_S,
        )
        return out

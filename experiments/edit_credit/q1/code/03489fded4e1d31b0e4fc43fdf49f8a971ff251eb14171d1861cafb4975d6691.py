import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    X, OUT,
    S, B, D,
    p: tl.constexpr,
):
    # OUT shape (S, B, D).  OUT[i, j, d] = x[j, i, d] / norm
    # norm = ( sum_{k in [0,S)} |x[j, k, d]|^p )^(1/p)
    # x contiguous (B, S, D): x[j, i, d] at j*(S*D) + i*D + d

    pid = tl.program_id(0)
    NUM = tl.num_programs(0)

    inv_p = 1.0 / p
    TINY: tl.constexpr = 1e-30

    base = pid
    step = NUM
    pos = base
    while pos < S * B:
        i = pos // B
        j = pos % B

        d_off = tl.arange(0, 32)
        d_mask = d_off < D

        x_val = tl.load(X + j * (S * D) + i * D + d_off, mask=d_mask, other=0.0)

        # accumulate sum of |x[j,k,d]|^p over k, for each d (vector of 32)
        norm_vec = tl.zeros((32,), dtype=X.dtype.element_ty)
        for k in range(0, S):
            xk = tl.load(X + j * (S * D) + k * D + d_off, mask=d_mask, other=0.0)
            ax = tl.maximum(tl.abs(xk), TINY)
            norm_vec += tl.exp(p * tl.log(ax))
        # norm = (norm_vec)^(1/p) = exp(inv_p * log(norm_vec))
        norm_vec = tl.exp(inv_p * tl.log(tl.maximum(norm_vec, TINY)))

        out_val = x_val / norm_vec
        tl.store(OUT + i * (B * D) + j * D + d_off, out_val, mask=d_mask)

        pos += step


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        NUM = 256
        _transpose_normalize_kernel[(NUM,)](
            x, out, S, B, D, self.p,
        )
        return out

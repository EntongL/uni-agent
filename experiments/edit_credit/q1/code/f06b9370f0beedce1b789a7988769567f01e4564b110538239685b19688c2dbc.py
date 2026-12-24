import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    c = tl.cos(x)
    # gelu (erf form): 0.5 * c * (1 + erf(c / sqrt(2)))
    # c is in [-1, 1], so t = c/sqrt(2) is in [-0.7071, 0.7071].
    # Compute erf(t) via a convergent Taylor series for high accuracy:
    #   erf(t) = (2/sqrt(pi)) * sum_{n>=0} (-1)^n t^(2n+1) / (n! (2n+1))
    t = c * 0.70710678118654752440
    t2 = t * t
    # P(t2) = sum_{n>=0} (-1)^n t2^n / (n! (2n+1))
    # term_0 = 1 ; term_n = term_{n-1} * (-t2) * (2n-1) / (n * (2n+1))
    # initialize as vectors (t2 is a vector) to keep loop-carried types consistent
    term = tl.full([BLOCK], 1.0, dtype=tl.float32)
    p = tl.full([BLOCK], 1.0, dtype=tl.float32)
    for n in tl.range(1, 12):
        n_f = tl.cast(n, tl.float32)
        term = term * (-t2) * (2.0 * n_f - 1.0) / (n_f * (2.0 * n_f + 1.0))
        p = p + term
    erf_t = (2.0 / 1.7724538509055160273) * t * p
    y = 0.5 * c * (1.0 + erf_t)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _cos_gelu_kernel[grid](x, out, n, BLOCK=block)
        return out

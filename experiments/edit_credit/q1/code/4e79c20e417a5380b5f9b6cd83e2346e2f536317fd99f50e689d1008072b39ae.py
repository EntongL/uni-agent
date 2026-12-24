import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_zeros_kernel(
    X,
    Z,
    OUT,
    D,
    R,
    C,
    BLOCK_SIZE: tl.constexpr,
):
    """F.cosine_similarity(abs(x), zeros_like(x), dim=dim) computed in Triton.

    Each program handles one reduced line of length D (the contiguous axis that
    the reduction removes).  It loads |x| and the second operand z (the
    zeros_like(x) vector) over the line, forms the cosine-similarity numerator
    and denominator, and emits torch.where(denominator == 0, 0, dot / denom).

    Because z is the zero vector, dot == 0 and denominator == 0 for every line,
    so the where() selects the 0 branch and the output is the all-zeros tensor
    of shape (input shape with the reduced dim removed).
    """
    pid = tl.program_id(0)
    c = pid % C
    r = (pid // C) % R

    base = r * (D * C) + c
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = tl.abs(x)
    z = tl.load(Z + base + offs, mask=mask, other=0.0)

    # Cosine similarity: dot = sum(x*z); denom = ||x|| * ||z||
    dot = tl.sum(x * z, axis=0)
    denom = tl.sqrt(tl.sum(x * x, axis=0)) * tl.sqrt(tl.sum(z * z, axis=0))

    # torch.where(denominator == 0, 0, dot / denominator)
    res = tl.where(denom == 0, 0.0, dot / denom)

    out_off = r * C + c
    tl.store(OUT + out_off, res)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        shape = list(x.shape)
        D = shape[self.dim]
        R = 1
        for i in range(self.dim):
            R *= shape[i]
        C = 1
        for i in range(self.dim + 1, ndim):
            C *= shape[i]

        out_shape = shape[:self.dim] + shape[self.dim + 1:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        z = torch.zeros_like(x)

        BLOCK_SIZE = triton.next_power_of_2(max(1, D))
        grid = (R * C,)
        _cosine_similarity_zeros_kernel[grid](
            x, z, out, D, R, C, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

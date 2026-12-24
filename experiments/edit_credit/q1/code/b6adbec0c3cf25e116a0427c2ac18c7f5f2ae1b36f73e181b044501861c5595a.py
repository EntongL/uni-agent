import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_zeros_kernel(
    X,
    OUT,
    dim,
    D,
    R,
    C,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute F.cosine_similarity(abs(x), zeros_like(x), dim=dim) in Triton.

    For each output element (one per reduction line) we load the whole reduced
    line of |x|, form the cosine-similarity numerator/denominator against the
    zero vector, and emit torch.where(denominator == 0, 0, dot / denominator).

    Because the second operand is the zero vector, dot == 0 and denominator == 0
    for every line, so the where() selects the 0 branch and the output is the
    all-zeros tensor of shape (input shape with `dim` removed).
    """
    pid = tl.program_id(0)

    # Decompose the linear output index into (r, c) where the reduced line is
    # the contiguous axis of length D sitting between the r- and c-axes.
    c = pid % C
    r = (pid // C) % R

    # Pointer to the start of this reduced line in the input tensor.
    base = r * (D * C) + c
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = tl.abs(x)

    # Cosine similarity against the zero vector:
    #   dot = sum(|x| * 0) = 0
    #   denom = sqrt(sum(|x|^2)) * sqrt(sum(0^2)) = 0
    dot = tl.sum(x * 0.0, axis=0)
    denom = tl.sqrt(tl.sum(x * x, axis=0)) * tl.sqrt(tl.sum(0.0 * 0.0, axis=0))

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

        BLOCK_SIZE = triton.next_power_of_2(max(1, D))
        grid = (R * C,)
        _cosine_similarity_zeros_kernel[grid](
            x, out, self.dim, D, R, C, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

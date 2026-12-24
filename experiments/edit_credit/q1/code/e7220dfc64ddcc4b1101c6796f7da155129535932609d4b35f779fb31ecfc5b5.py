import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_and_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2_over_sqrt_pi = 0.7978845608028654
    gelu = 0.5 * x * (1.0 + tl.math.erf(x * sqrt2_over_sqrt_pi))
    # torch.logical_and on floats == bitwise AND of IEEE-754 bit patterns,
    # interpreted as a boolean (nonzero == True).
    gi = gelu.to(tl.int32, bitcast=True)
    yi = y.to(tl.int32, bitcast=True)
    result = (gi & yi) != 0
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _gelu_and_kernel[grid](x, y, out, n, BLOCK=block)
        return out

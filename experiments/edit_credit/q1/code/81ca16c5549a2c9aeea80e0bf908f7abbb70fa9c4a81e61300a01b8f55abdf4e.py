import torch
import torch.nn as nn
import triton
import triton.language as tl


# erf built from tl.exp + Abramowitz & Stegun 7.1.26 polynomial (|err| < 1.5e-7).
# tl.math.erf lowers incorrectly on this backend. relu(x) >= 0 so only the
# non-negative branch is needed. Coefficients inlined as literals below.


@triton.jit
def _relu_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)

    v = tl.maximum(x, 0.0)  # relu(x), v >= 0

    # exact gelu(v) = 0.5 * v * (1 + erf(v / sqrt(2))).
    # Evaluate erf at w = v/sqrt(2) >= 0 via A&S 7.1.26 built from tl.exp.
    w = v * 0.7071067811865476  # v / sqrt(2)
    tw = 1.0 / (1.0 + 0.3275911 * w)
    tw2 = tw * tw
    polyw = (0.254829592 * tw - 0.284496736 * tw2 + 1.421413741 * (tw2 * tw)
             - 1.453152027 * (tw2 * tw2) + 1.061405429 * (tw2 * tw2 * tw))
    erf_w = 1.0 - polyw * tl.exp(-w * w)

    y = 0.5 * v * (1.0 + erf_w)
    tl.store(Y + block_offset, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y

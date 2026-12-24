import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma asymptotic expansion:
    # psi(x) = log(x) - 1/(2x) - sum_{k=1}^{N} B_{2k} / (2k * x^{2k})
    # B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730
    inv = 1.0 / x
    inv2 = inv * inv
    result = tl.log(x) - 0.5 * inv
    result = result - (1.0 / 12.0) * inv2
    result = result + (1.0 / 120.0) * inv2 * inv2
    result = result - (1.0 / 252.0) * inv2 * inv2 * inv2
    result = result + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    result = result - (5.0 / 660.0) * inv2 * inv2 * inv2 * inv2 * inv2
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

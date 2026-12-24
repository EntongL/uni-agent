import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series expansion for x > 0:
    # psi(x) = log(x) - 1/(2x) - sum_{k=1}^{inf} B_{2k} / (2k * x^{2k})
    # Use the asymptotic expansion with enough terms for float32 precision.
    # For small x, shift up: psi(x) = psi(x + m) - sum_{k=0}^{m-1} 1/(x + k)
    # Shift to bring x into a range where asymptotic series converges well.
    m = 8
    shifted = x + m
    # Asymptotic expansion of digamma at large argument:
    # psi(z) ~ log(z) - 1/(2z) - 1/(12z^2) + 1/(120z^4) - 1/(252z^6) + 1/(240z^8) - 5/(660z^10)
    inv = 1.0 / shifted
    inv2 = inv * inv
    result = tl.log(shifted) - 0.5 * inv \
        - (1.0 / 12.0) * inv2 \
        + (1.0 / 120.0) * inv2 * inv2 \
        - (1.0 / 252.0) * inv2 * inv2 * inv2 \
        + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    # Subtract the shift terms: psi(x) = psi(x+m) - sum_{k=0}^{m-1} 1/(x+k)
    for k in tl.static_range(m):
        result = result - 1.0 / (x + k)
    tl.store(out_ptr + offs, result, mask=mask)


def _launch_kernel(x, out):
    n_elements = x.numel()
    BLOCK = 128
    grid = (triton.cdiv(n_elements, BLOCK),)
    _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _launch_kernel(x, out)
        return out

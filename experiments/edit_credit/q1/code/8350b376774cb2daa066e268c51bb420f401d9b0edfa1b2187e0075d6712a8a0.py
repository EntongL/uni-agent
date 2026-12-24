import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr, M: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via shift + asymptotic expansion
    # psi(x) = psi(x + M) - sum_{k=0}^{M-1} 1/(x + k)
    # psi(z) ~ log(z) - 1/(2z) - 1/(12z^2) + 1/(120z^4) - 1/(252z^6) + 1/(240z^8)
    shifted = x + M
    inv = 1.0 / shifted
    inv2 = inv * inv
    result = tl.log(shifted) - 0.5 * inv \
        - (1.0 / 12.0) * inv2 \
        + (1.0 / 120.0) * inv2 * inv2 \
        - (1.0 / 252.0) * inv2 * inv2 * inv2 \
        + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
    for k in tl.static_range(M):
        result = result - 1.0 / (x + k)
    tl.store(out_ptr + offs, result, mask=mask)


def _launch_kernel(x, out):
    n_elements = x.numel()
    BLOCK = 128
    grid = (triton.cdiv(n_elements, BLOCK),)
    _abs_digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK, M=8)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _launch_kernel(x, out)
        return out

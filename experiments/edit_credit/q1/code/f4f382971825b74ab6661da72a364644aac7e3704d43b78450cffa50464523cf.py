import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via series: psi(x) for x >= 1
    # psi(x) = log(x) - 1/(2x) - sum_{k=1}^{K} B_{2k} / (2k x^{2k})
    # Use reflection: psi(x) = psi(x+1) - 1/x for small x, but x>=1 here after abs
    # For x in [1, inf): use asymptotic expansion after shifting
    # Shift up until x >= 8 for accuracy
    result = tl.zeros_like(x)
    shifted = x
    k = 0
    while k < 8:
        # psi(y) = psi(y+1) - 1/y
        result = result - 1.0 / shifted
        shifted = shifted + 1.0
        k += 1
    # Now shifted >= 9, use asymptotic expansion
    # psi(y) ~ log(y) - 1/(2y) - 1/(12y^2) + 1/(120y^4) - 1/(252y^6) + 1/(240y^8)
    inv_y = 1.0 / shifted
    inv_y2 = inv_y * inv_y
    result = result + tl.log(shifted) - 0.5 * inv_y - inv_y2 / 12.0 + inv_y2 * inv_y2 / 120.0 - inv_y2 * inv_y2 * inv_y2 / 252.0
    tl.store(out_ptr + offs, result, mask=mask)


def _get_grid(n_elements, block_size):
    return (triton.cdiv(n_elements, block_size),)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 256
        grid = _get_grid(n_elements, block_size)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=block_size)
        return out

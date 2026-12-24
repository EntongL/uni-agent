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
    zero_mask = x == 0
    x_safe = tl.where(zero_mask, 1.0, x)
    result = tl.zeros([BLOCK], dtype=tl.float32)
    # shift up until x >= 8, accumulating 1/x terms
    while tl.min(x_safe) < 8.0:
        result = result + 1.0 / x_safe
        x_safe = x_safe + 1.0
    # asymptotic expansion for digamma(z), z >= 8
    inv = 1.0 / x_safe
    inv2 = inv * inv
    c = 691.0 / 32760.0
    c = c - inv2 * (5.0 / 660.0)
    c = c + inv2 * (1.0 / 240.0)
    c = c - inv2 * (1.0 / 252.0)
    c = c + inv2 * (1.0 / 120.0)
    c = c + inv2 * (1.0 / 12.0)
    poly = inv2 * c
    result = result + tl.log(x_safe) - 0.5 * inv - poly
    result = tl.where(zero_mask, float('-inf'), result)
    tl.store(out_ptr + offs, result, mask=mask)


def _launch(x, out):
    n = x.numel()
    BLOCK = 256
    grid = (triton.cdiv(n, BLOCK),)
    _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _launch(x, out)
        return out

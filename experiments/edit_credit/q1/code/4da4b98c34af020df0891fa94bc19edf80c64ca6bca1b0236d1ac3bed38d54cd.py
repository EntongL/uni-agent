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
    x_safe = tl.where(x == 0, 1.0, x)
    result = tl.zeros([BLOCK], dtype=tl.float32)
    # Fixed shift: after 7 increments every lane is >= 8, so the
    # asymptotic expansion is valid. Uniform count avoids tl.min on
    # masked lanes (which hold 0) causing an infinite loop.
    for _ in tl.static_range(7):
        result = result + 1.0 / x_safe
        x_safe = x_safe + 1.0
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
    result = tl.where(x == 0, float('-inf'), result)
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

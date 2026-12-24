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
    # digamma via series expansion / reflection
    y = x
    # shift up until y is large enough for asymptotic expansion
    # digamma(z) = digamma(z + n) - sum_{k=0}^{n-1} 1/(z + k)
    n = tl.where(y < 8.0, 8 - y.to(tl.int32), 0).to(tl.float32)
    # iterative sum for the shift
    s = tl.zeros_like(y)
    for i in range(0, 8):
        k = i.to(tl.float32)
        cond = (k < n) & (y + k > 0)
        s += tl.where(cond, 1.0 / (y + k), 0.0)
    z = y + n
    # asymptotic expansion of digamma for large z
    inv = 1.0 / z
    inv2 = inv * inv
    poly = (1.0 / 12.0) * inv2 - (1.0 / 360.0) * inv2 * inv2 + (1.0 / 1260.0) * inv2 * inv2 * inv2
    result = tl.log(z) - 0.5 * inv - poly
    result = result - s
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _abs_digamma_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    # Compute digamma in float64 to match the reference, then convert the
    # per-element result to float32 so the reduction uses a supported dtype.
    # (The backend rejects both double->float casts on the load and f64 cumsum.)
    z = x
    result = tl.log(z)
    two_z = 2.0 * z
    result = result - (1.0 / two_z)
    inv = 1.0 / (z * z)
    result = result - (0.08333333333333333) * inv
    inv = inv / (z * z)
    result = result + (0.008333333333333333) * inv
    inv = inv / (z * z)
    result = result - (0.003968253968253968) * inv
    inv = inv / (z * z)
    result = result + (0.004166666666666667) * inv
    inv = inv / (z * z)
    result = result - (0.007575757575757576) * inv
    inv = inv / (z * z)
    result = result + (0.021092796092796094) * inv
    prefix = tl.cumsum(result.to(tl.float32), axis=0)
    tl.store(out_ptr + offs, prefix.to(tl.float64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (1,)
        _digamma_cumsum_kernel[grid](x, out, BLOCK=5)
        return out

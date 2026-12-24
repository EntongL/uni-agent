import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # compute in f32 (backend supports f32 cumsum/reduction), cast back to f64 on store
    z = x.to(tl.float32)
    result = tl.log(z) - 1.0 / (2.0 * z)
    inv = 1.0 / (z * z)
    result = result - (1.0 / 12.0) * inv
    inv = inv / (z * z)
    result = result + (1.0 / 120.0) * inv
    inv = inv / (z * z)
    result = result - (1.0 / 252.0) * inv
    inv = inv / (z * z)
    result = result + (1.0 / 240.0) * inv
    inv = inv / (z * z)
    result = result - (1.0 / 132.0) * inv
    inv = inv / (z * z)
    result = result + (691.0 / 32760.0) * inv
    prefix = tl.cumsum(result, axis=0)
    tl.store(out_ptr + offs, prefix.to(tl.float64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 16
        grid = (1,)
        _digamma_cumsum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

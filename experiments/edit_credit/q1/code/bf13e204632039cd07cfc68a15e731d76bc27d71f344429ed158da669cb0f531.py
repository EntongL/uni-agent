import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    z = x
    c1 = tl.full([BLOCK], 2.0, dtype=tl.float32)
    result = tl.log(z) - tl.full([BLOCK], 1.0, dtype=tl.float32) / (c1 * z)
    inv = tl.full([BLOCK], 1.0, dtype=tl.float32) / (z * z)
    result = result - (tl.full([BLOCK], 1.0, dtype=tl.float32) / 12.0) * inv
    inv = inv / (z * z)
    result = result + (tl.full([BLOCK], 1.0, dtype=tl.float32) / 120.0) * inv
    inv = inv / (z * z)
    result = result - (tl.full([BLOCK], 1.0, dtype=tl.float32) / 252.0) * inv
    inv = inv / (z * z)
    result = result + (tl.full([BLOCK], 1.0, dtype=tl.float32) / 240.0) * inv
    inv = inv / (z * z)
    result = result - (tl.full([BLOCK], 1.0, dtype=tl.float32) / 132.0) * inv
    inv = inv / (z * z)
    result = result + (tl.full([BLOCK], 691.0, dtype=tl.float32) / 32760.0) * inv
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

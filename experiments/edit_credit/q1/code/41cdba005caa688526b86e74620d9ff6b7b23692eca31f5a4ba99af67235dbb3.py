import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via asymptotic expansion: psi(z) = ln(z) - 1/(2z) - sum B_{2k}/(2k z^{2k})
    z = x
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
    # inclusive prefix sum via Hillis-Steele scan
    # at each step, add the value from 'offset' positions earlier (0 if out of range)
    index = tl.arange(0, BLOCK)
    for s in tl.static_range(4):
        offset = 1 << s
        src = index - offset
        valid = src >= 0
        # gather result at position 'src' for each lane: use roll by offset
        shifted = tl.roll(result, offset)
        shifted = tl.where(valid, shifted, 0.0)
        result = result + shifted
    tl.store(out_ptr + offs, result, mask=mask)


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

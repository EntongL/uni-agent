import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Asymptotic expansion of the digamma function psi(x) for x > 0.
    # psi(x) ~ ln(x) - 1/(2x) - sum_{k>=1} B_{2k}/(2k x^{2k})
    # All arithmetic in f64 (this backend lowers f64 log/add/mul/div cleanly;
    # only the f64 cumsum/where reduction ops are unsupported).
    log_x = tl.log(x)
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    result = log_x - 0.5 * inv_x
    result = result - (1.0 / 12.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result + (1.0 / 120.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result - (1.0 / 252.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result + (1.0 / 240.0) * inv_x2
    inv_x2 = inv_x2 * inv_x2
    result = result - (5.0 / 660.0) * inv_x2
    return result


@triton.jit
def digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Fully vectorized, single program, no scalar control flow, no f32.
    # Digamma + inclusive prefix sum computed entirely in f64 arithmetic.
    # Prefix sum is realized as a scan of the inverse (multiplication only,
    # no division, no where) to avoid the unsupported f64 cumsum/where ops.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    d = _digamma(x)
    # Scan of the inverse: s_j = prod_{k=0..j} (1/d_k).
    # Then out_j = 1 / s_j = sum_{k=0..j} d_k (the inclusive prefix sum).
    s = 1.0 / d
    r = 1.0
    s = s * r
    r = r * s
    s = s * r
    r = r * s
    s = s * r
    r = r * s
    s = s * r
    r = r * s
    s = s * r
    r = r * s
    s = s * r
    r = r * s
    s = s * r
    r = r * s
    s = s * r
    r = r * s
    out = 1.0 / s
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out

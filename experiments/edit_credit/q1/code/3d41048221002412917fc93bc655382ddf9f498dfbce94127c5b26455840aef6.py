import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Asymptotic expansion of the digamma function psi(x) for x > 0.
    # psi(x) ~ ln(x) - 1/(2x) - sum_{k>=1} B_{2k}/(2k x^{2k})
    # Computed in f32 (the backend lowers f32 arithmetic/cumsum cleanly).
    x = x.to(tl.float32)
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
    # Fully vectorized, single program, no scalar control flow.
    # Digamma + inclusive prefix sum computed in f32 (backend-supported),
    # then cast back to f64 for the store to match the reference dtype.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    d = _digamma(x)
    d = tl.where(mask, d, 0.0)
    c = tl.cumsum(d, axis=0)
    tl.store(out_ptr + offs, c.to(tl.float64), mask=mask)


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

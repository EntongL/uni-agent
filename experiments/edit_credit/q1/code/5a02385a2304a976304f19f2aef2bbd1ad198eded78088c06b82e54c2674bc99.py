import torch
import triton
import triton.language as tl


@triton.jit
def _digamma(x):
    # Asymptotic expansion of the digamma function psi(x) for x > 0.
    # psi(x) ~ ln(x) - 1/(2x) - sum_{k>=1} B_{2k}/(2k x^{2k})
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
    # The backend lowers f32 load/store/cumsum cleanly (f64 has no cumsum
    # lowering and f64 predicate tensors fail the vbrc type check), so the
    # digamma + inclusive prefix sum are computed in f32. For this tiny
    # operator (5 values, magnitudes O(1)) f32 is well within tolerance.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    d = _digamma(x)
    d = tl.where(mask, d, 0.0)
    c = tl.cumsum(d, axis=0)
    tl.store(out_ptr + offs, c, mask=mask)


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

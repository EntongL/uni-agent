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
    # Single program handles the whole small vector.
    # Compute digamma for each element, then a manual inclusive prefix sum
    # (avoid tl.cumsum which is unsupported for f64 on this backend).
    d = tl.zeros([BLOCK], dtype=tl.float64)
    for i in tl.range(0, BLOCK):
        d = tl.where(i == 0, 0.0, d)
    # Load all digamma values into a register array via a loop and accumulate.
    # Since BLOCK is small and a compile-time constant, unroll the prefix sum.
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    running = tl.zeros([1], dtype=tl.float64)
    for i in tl.range(0, BLOCK):
        mask = i < N
        xi = tl.load(x_ptr + i, mask=mask, other=1.0)
        di = _digamma(xi)
        di = tl.where(mask, di, 0.0)
        running = running + di
        acc = tl.where(tl.arange(0, BLOCK) == i, running, acc)
    tl.store(out_ptr + tl.arange(0, BLOCK), acc, mask=tl.arange(0, BLOCK) < N)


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

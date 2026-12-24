import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single program handles the whole (small) 1-D vector.
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via series expansion: psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{M} B_{2k}/(2k x^{2k})
    # For positive x, use reflection/recurrence to reduce to large argument then use
    # asymptotic expansion. Simpler: use the standard asymptotic for x >= 1.
    # digamma(x) ~ ln(x) - 1/(2x) - 1/(12 x^2) + 1/(120 x^4) - 1/(252 x^6) + 1/(240 x^8) - 5/(660 x^10)
    # For small x (x < 1), use psi(x) = psi(x+1) - 1/x.
    # Here inputs are >= 1, but handle generally by shifting up.
    # Shift to make x >= 1: count how many shifts needed.
    # Since x is a vector, do elementwise shift via recurrence.
    # Use: while any element < 1, add 1 and subtract 1/original.
    # For a small fixed vector, do a bounded number of shifts.
    result = x
    # recurrence buffer: psi(x) = psi(x+k) - sum_{i=0}^{k-1} 1/(x+i)
    # We'll shift until all >= 8 for good asymptotic accuracy.
    # Bounded loop (max 16 shifts) is safe for typical positive inputs.
    shift_count = tl.zeros((), dtype=tl.int32)
    # Determine max needed shift: elements below 8 need (8 - floor(x)) shifts.
    # Do a fixed number of conditional shifts.
    for _ in tl.range(0, 16):
        need = tl.max(tl.where(result < 8.0, 1, 0))
        if need == 0:
            break
        # subtract 1/result from the digamma accumulation, then result += 1
        # We track the correction term separately.
        result = result  # placeholder
    # Simpler and robust approach: compute digamma with the asymptotic series
    # after shifting each element up to >= 8, tracking the correction.
    # Reset: work on original x.
    val = x
    corr = tl.zeros_like(val)
    for _ in tl.range(0, 16):
        low = val < 8.0
        if tl.max(tl.where(low, 1, 0)) == 0:
            break
        corr = corr + tl.where(low, 1.0 / val, 0.0)
        val = tl.where(low, val + 1.0, val)
    # asymptotic digamma for val >= 8
    inv = 1.0 / val
    inv2 = inv * inv
    dig = (tl.log(val) - 0.5 * inv
           - inv2 * (1.0 / 12.0
                     - inv2 * (1.0 / 120.0
                               - inv2 * (1.0 / 252.0
                                         - inv2 * (1.0 / 240.0
                                                   - inv2 * (5.0 / 660.0))))))
    dig = dig - corr
    cum = tl.cumsum(dig, axis=0)
    tl.store(out_ptr + offs, cum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out

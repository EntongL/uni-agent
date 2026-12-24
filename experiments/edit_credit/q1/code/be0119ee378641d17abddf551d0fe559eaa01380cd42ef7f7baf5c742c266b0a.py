import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N):
    # Scalar loop over each element: no vector reductions (f64 reductions
    # are unsupported on this backend). digamma via recurrence shift-up to
    # >= 8 then asymptotic expansion; running sum for the inclusive cumsum.
    acc = tl.zeros((), dtype=tl.float64)
    for i in range(N):
        x = tl.load(x_ptr + i)
        val = x
        corr = tl.zeros((), dtype=tl.float64)
        for _ in range(16):
            if val < tl.full((), 8.0, dtype=tl.float64):
                corr = corr + tl.full((), 1.0, dtype=tl.float64) / val
                val = val + tl.full((), 1.0, dtype=tl.float64)
            else:
                pass
        inv = tl.full((), 1.0, dtype=tl.float64) / val
        inv2 = inv * inv
        dig = (tl.log(val) - tl.full((), 0.5, dtype=tl.float64) * inv
               - inv2 * (tl.full((), 1.0 / 12.0, dtype=tl.float64)
                         - inv2 * (tl.full((), 1.0 / 120.0, dtype=tl.float64)
                                   - inv2 * (tl.full((), 1.0 / 252.0, dtype=tl.float64)
                                             - inv2 * (tl.full((), 1.0 / 240.0, dtype=tl.float64)
                                                       - inv2 * (tl.full((), 5.0 / 660.0, dtype=tl.float64)))))))
        dig = dig - corr
        acc = acc + dig
        tl.store(out_ptr + i, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty_like(x)
        _digamma_cumsum_kernel[(1,)](x, out, N)
        return out

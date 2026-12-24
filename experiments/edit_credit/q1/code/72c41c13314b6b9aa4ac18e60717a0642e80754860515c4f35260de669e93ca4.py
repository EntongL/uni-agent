import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N):
    # f32 arithmetic (f64 math ops are unsupported on this backend); the
    # result is written to the f64 output buffer. Scalar loop: digamma via
    # recurrence shift-up to >= 8 then asymptotic expansion; running sum for
    # the inclusive cumsum.
    acc = 0.0
    for i in range(N):
        x = tl.load(x_ptr + i).to(tl.float32)
        val = x
        corr = 0.0
        for _ in range(16):
            if val < 8.0:
                corr = corr + 1.0 / val
                val = val + 1.0
            else:
                pass
        inv = 1.0 / val
        inv2 = inv * inv
        dig = (tl.log(val) - 0.5 * inv
               - inv2 * (1.0 / 12.0
                         - inv2 * (1.0 / 120.0
                                   - inv2 * (1.0 / 252.0
                                             - inv2 * (1.0 / 240.0
                                                       - inv2 * (5.0 / 660.0))))))
        dig = dig - corr
        acc = acc + dig
        tl.store(out_ptr + i, acc.to(tl.float64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        out = torch.empty_like(x)
        _digamma_cumsum_kernel[(1,)](x, out, N)
        return out

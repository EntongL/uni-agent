import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # Shift x up by recurrence so the asymptotic expansion converges fast:
    #   psi(x) = psi(x + S) - sum_{k=0}^{S-1} 1 / (x + k)
    # Use S = 8 so that (x + S) >= 9 and 1/(x+S) is small.
    s0 = x
    s1 = x + 1.0
    s2 = x + 2.0
    s3 = x + 3.0
    s4 = x + 4.0
    s5 = x + 5.0
    s6 = x + 6.0
    s7 = x + 7.0
    sub = (1.0 / s0 + 1.0 / s1 + 1.0 / s2 + 1.0 / s3
           + 1.0 / s4 + 1.0 / s5 + 1.0 / s6 + 1.0 / s7)
    y = x + 8.0
    inv = 1.0 / y
    inv2 = inv * inv
    asy = (tl.log(y) - 0.5 * inv
           - inv2 * (1.0 / 12.0
                     - inv2 * (1.0 / 120.0
                               - inv2 * (1.0 / 252.0
                                         - inv2 * (1.0 / 240.0
                                                   - inv2 * (1382.0 / 555.0
                                                             * inv2))))))
    dig = asy - sub
    # inclusive prefix sum
    cum = tl.cumsum(dig, axis=0)
    tl.store(out_ptr + offs, cum, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x32 = x.contiguous().to(torch.float32)
        N = x32.shape[0]
        out = torch.empty((N,), dtype=torch.float32, device=x32.device)
        BLOCK = triton.next_power_of_2(N)
        _digamma_cumsum_kernel[(1,)](x32, out, N, BLOCK=BLOCK)
        return out

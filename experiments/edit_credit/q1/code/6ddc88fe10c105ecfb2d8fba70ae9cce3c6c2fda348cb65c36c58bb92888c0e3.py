import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # digamma asymptotic expansion (accurate for x >= 1)
    inv = 1.0 / x
    inv2 = inv * inv
    dig = (tl.log(x) - 0.5 * inv
           - inv2 * (1.0 / 12.0
                     - inv2 * (1.0 / 120.0
                               - inv2 * (1.0 / 252.0
                                         - inv2 * (1.0 / 240.0
                                                   - inv2 * (5.0 / 660.0))))))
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

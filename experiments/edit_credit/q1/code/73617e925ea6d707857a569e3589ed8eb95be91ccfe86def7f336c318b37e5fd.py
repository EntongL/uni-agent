import torch
import triton
import triton.language as tl


@triton.jit
def digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # The BiSheng backend lowers cumsum for f32 but not f64, so do the
    # digamma + prefix-sum math in f32 and cast the result back to the
    # f64 output dtype on store.
    xf = x.to(tl.float32)
    # digamma via Euler-Maclaurin reflection for small positive x:
    #   psi(x) = psi(x + m) - sum_{k=0}^{m-1} 1/(x + k)
    # with m = 6, so the argument is >= x + 6 (>= 7 for x >= 1).
    y = xf + 6.0
    inv = 1.0 / y
    inv2 = inv * inv
    # asymptotic series for psi(y), y >= 7
    psi_y = tl.log(y) - 0.5 / y - (1.0 / 12.0) * inv2 + (1.0 / 120.0) * inv2 * inv2 - (1.0 / 252.0) * inv2 * inv2 * inv2
    psi_x = psi_y - (1.0 / xf + 1.0 / (xf + 1.0) + 1.0 / (xf + 2.0) + 1.0 / (xf + 3.0) + 1.0 / (xf + 4.0) + 1.0 / (xf + 5.0))
    out = tl.cumsum(psi_x, axis=0)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        BLOCK = max(16, triton.next_power_of_2(N))
        out = torch.empty_like(x)
        digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # digamma(z) via the asymptotic series digamma(z) = ln(z) - 1/(2z) - sum B2k/(2k z^2k),
    # with the argument-reduction recurrence digamma(z) = digamma(z+1) - 1/z to raise x
    # up to z >= 10 for series accuracy.  All computation in f64.
    z = x
    acc = tl.zeros_like(x)
    for k in range(0, 10):
        cond = z < 10.0
        z = tl.where(cond, z + 1.0, z)
        acc = tl.where(cond, acc - 1.0 / (x + k), acc)
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    series = (inv_z2 * (1.0 / 6.0)
              + inv_z2 * inv_z2 * (-1.0 / 30.0)
              + inv_z2 * inv_z2 * inv_z2 * (1.0 / 42.0)
              + inv_z2 * inv_z2 * inv_z2 * inv_z2 * (-1.0 / 30.0))
    dig = tl.log(z) - 0.5 * inv_z - series + acc
    # inclusive prefix sum over the block (f64)
    result = tl.zeros_like(x)
    run = tl.zeros((), dtype=x.dtype)
    for i in range(0, BLOCK):
        elem = tl.sum(tl.where(offs == i, dig, 0.0))
        run += elem
        result = tl.where(offs == i, run, result)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1
        while BLOCK < n:
            BLOCK = BLOCK * 2
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out

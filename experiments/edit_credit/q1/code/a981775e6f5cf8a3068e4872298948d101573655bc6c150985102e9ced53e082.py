import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via series: psi(x) = ln(x) - 1/(2x) - sum_{k>=1} B_{2k}/(2k) * x^{-2k}
    inv_y2 = 1.0 / (x * x)
    s = inv_y2 * (1.0 / 6.0
                  + inv_y2 * (-1.0 / 30.0
                  + inv_y2 * (1.0 / 42.0
                  + inv_y2 * (-1.0 / 30.0
                  + inv_y2 * (5.0 / 66.0)))))
    psi = tl.log(x) - 0.5 / x - s
    # inclusive prefix scan via sequential loop (f64 not supported by tl.cumsum)
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for i in range(0, BLOCK):
        e = tl.sum(tl.where(offs == i, psi, 0.0))
        acc += e
        acc = tl.where(offs >= i, acc, acc)
    # acc now holds running total; recompute inclusive properly
    result = tl.zeros([BLOCK], dtype=tl.float64)
    run = tl.zeros([], dtype=tl.float64)
    for i in range(0, BLOCK):
        e = tl.sum(tl.where(offs == i, psi, 0.0))
        run += e
        result = tl.where(offs == i, run, result)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (1,)
        _digamma_cumsum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

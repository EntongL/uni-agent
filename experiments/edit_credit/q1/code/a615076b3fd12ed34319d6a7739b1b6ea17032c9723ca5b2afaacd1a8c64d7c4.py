import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # digamma via series: psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{inf} B_{2k}/(2k x^{2k})
    # Use a stable numerical form: for x>0,
    # psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{K} B_{2k}/(2k) * x^{-2k}
    # Bernoulli numbers B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66
    y = x
    # series in 1/y^2
    inv_y2 = 1.0 / (y * y)
    s = inv_y2 * (1.0 / 6.0
                  + inv_y2 * (-1.0 / 30.0
                  + inv_y2 * (1.0 / 42.0
                  + inv_y2 * (-1.0 / 30.0
                  + inv_y2 * (5.0 / 66.0)))))
    psi = tl.log(y) - 0.5 / y - s
    acc = tl.cumsum(psi, axis=0)
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _digamma_cumsum_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

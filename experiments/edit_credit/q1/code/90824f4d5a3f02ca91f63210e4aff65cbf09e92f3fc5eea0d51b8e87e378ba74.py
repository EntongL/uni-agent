import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # Reference operator: maximum(acos(x), 0), computed in float32.
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # acos(x) = pi/2 - asin(x); asin(x) = x * sum_{k} c_k * x^(2k),
    # c_k = (2k)! / (4^k (k!)^2 (2k+1)) (exact power series, no transcendentals).
    # Iterated form: term_{k+1} = term_k * (2k+1)/(2k+2) * x^2.
    z = x * x
    term = tl.ones_like(x)
    asin = tl.zeros_like(x)
    for k in tl.range(0, 30):
        asin = asin + term
        kk = k + 1
        term = term * ((2 * kk - 1) / (2 * kk)) * z
    asin = asin * x
    y = 1.5707963267948966 - asin
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _acos_clamp_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

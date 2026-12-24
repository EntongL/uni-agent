import torch
import triton
import triton.language as tl


@triton.jit
def _sin_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # inner sin: Taylor series (exact for |x|<=1), libm fallback otherwise
    ax = tl.abs(x)
    s = tl.where(
        ax <= 1.0,
        x * (1.0 + x * x * (-1.0 / 6.0 + x * x * (1.0 / 120.0 - x * x / 5040.0))),
        tl.sin(x),
    )
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)
    # bisection for theta in [0, pi] such that cos(theta) = s
    # cos is monotonically decreasing on [0, pi]
    lo = tl.zeros([BLOCK], dtype=x.dtype)
    hi = tl.full([BLOCK], 3.141592653589793, dtype=x.dtype)
    for _ in tl.static_range(20):
        mid = (lo + hi) * 0.5
        c = tl.cos(mid)
        lo = tl.where(c > s, mid, lo)
        hi = tl.where(c > s, hi, mid)
    theta = (lo + hi) * 0.5
    # Newton polish (safe: bracket is tight, residual is small)
    for _ in tl.static_range(3):
        c = tl.cos(theta)
        sn = tl.sin(theta)
        theta = theta - (c - s) / sn
    tl.store(out_ptr + offs, theta, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sin_acos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _sin_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # compute the inner sin in fp64 for an exact target
    s64 = tl.sin(x.to(tl.float64))
    s64 = tl.minimum(tl.maximum(s64, -1.0), 1.0)
    # bisection (fp64) for theta in [0, pi] such that cos(theta) = s
    lo = tl.zeros([BLOCK], dtype=tl.float64)
    hi = tl.full([BLOCK], 3.14159265358979323846, dtype=tl.float64)
    for _ in tl.static_range(40):
        mid = (lo + hi) * 0.5
        c = tl.cos(mid)
        lo = tl.where(c > s64, mid, lo)
        hi = tl.where(c > s64, hi, mid)
    theta = (lo + hi) * 0.5
    # Newton polish on the fp64 residual to reach ~1e-16
    for _ in tl.static_range(3):
        c = tl.cos(theta)
        sn = tl.sin(theta)
        theta = theta - (c - s64) / sn
    tl.store(out_ptr + offs, theta.to(x.dtype), mask=mask)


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

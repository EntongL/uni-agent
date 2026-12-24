import torch
import triton
import triton.language as tl


@triton.jit
def _sin_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sin(x)
    # clamp to [-1, 1] to match torch.acos domain handling
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)
    # solve cos(theta) = s for theta in [0, pi]
    # Newton with bisection fallback for robustness
    lo = tl.zeros([BLOCK], dtype=x.dtype)
    hi = tl.full([BLOCK], 3.141592653589793, dtype=x.dtype)
    theta = tl.full([BLOCK], 1.5707963267948966, dtype=x.dtype)
    for _ in tl.static_range(12):
        c = tl.cos(theta)
        sn = tl.sin(theta)
        step = (c - s) / sn
        cand = theta - step
        # if Newton step leaves [lo, hi], fall back to bisection
        mid = (lo + hi) * 0.5
        cand = tl.where((cand < lo) | (cand > hi), mid, cand)
        # update bracket: cos decreasing on [0, pi]
        cc = tl.cos(cand)
        lo = tl.where(cc > s, cand, lo)
        hi = tl.where(cc > s, hi, cand)
        theta = cand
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

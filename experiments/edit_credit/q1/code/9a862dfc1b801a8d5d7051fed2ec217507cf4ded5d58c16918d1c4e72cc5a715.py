import torch
import triton
import triton.language as tl


@triton.jit
def _sqrt_acos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sqrt(x)
    # clamp to valid acos domain [0, 1]
    s = tl.minimum(tl.maximum(s, 0.0), 1.0)
    # acos(s) = 2 * atan2(sqrt(1 - s^2), s)
    # for s > 0, atan2(t, s) == atan(t / s)
    one_minus = tl.maximum(1.0 - s * s, 0.0)
    t = tl.sqrt(one_minus)
    r = t / tl.maximum(s, 1e-30)
    y = 2.0 * tl.math.atan(r)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sqrt_acos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

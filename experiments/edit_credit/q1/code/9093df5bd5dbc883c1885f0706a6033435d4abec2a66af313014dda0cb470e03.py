import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    z = tl.minimum(tl.maximum(x, 0.0), 0.9999999)

    # Newton iteration on cos(theta) = z, solving for theta in [0, pi/2].
    t = 1.5707963 * (1.0 - z)
    for _ in tl.range(0, 10):
        c = tl.cos(t)
        s = tl.sin(t)
        t = t - (c - z) / s
    # Series fallback for the pole x -> 1 where Newton diverges (sin(t) ~ 0).
    # Use the unclamped input so the small difference 1 - x is well resolved.
    near1 = x > 0.9999999
    d = 1.0 - x
    series = tl.sqrt(2.0 * d) * (1.0 + d / 12.0 + 3.0 * d * d / 320.0)
    series = tl.minimum(series, 0.0014142)
    t = tl.where(near1, series, t)

    y = tl.maximum(t, tl.zeros([BLOCK_SIZE], dtype=tl.float32))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_maximum_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

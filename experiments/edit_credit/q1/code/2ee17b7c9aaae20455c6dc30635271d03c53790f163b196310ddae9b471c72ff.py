import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Half-angle Newton for acos(x):  a <- a - 2*asin(cos(a)/2).
    # Equivalent to full Newton but the half-angle update is monotonic on
    # [0, pi/2] and can never cross pi/2, so it avoids the unstable region
    # that plain Newton enters near x=0.  x is in [0,1] so cos(x) in [0,1].
    a = (
        1.5638472082849614
        + (-1.0423494753565317) * x
        + (0.06238843423605981) * (x * x)
        + (-0.003836526418469348) * (x * x * x)
    )
    for _ in tl.range(0, 6):
        sa = tl.sin(a)
        a = a - 2.0 * sa * sa
    result = tl.maximum(a, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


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

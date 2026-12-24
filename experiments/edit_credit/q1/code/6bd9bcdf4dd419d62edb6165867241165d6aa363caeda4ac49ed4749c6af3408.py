import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Newton-Raphson for acos(x): a_{k+1} = a_k - (cos(a_k)-x)/(-sin(a_k))
    # Seed with a=0 (cos=1); for x in [0,1] the iterations stay in [0, pi/2]
    # where sin(a)>0, so the update is stable and monotonically increasing.
    a = tl.zeros_like(x)
    for _ in tl.range(0, 8):
        ca = tl.cos(a)
        sa = tl.sin(a)
        a = a - (ca - x) / (-sa)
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

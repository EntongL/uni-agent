import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr,
                      n_elements,
                      BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = x - y
    ss = tl.sum(d * d)
    dist = tl.sqrt(ss)
    pi = tl.constexpr(3.14159265358979323846)
    arg = pi * dist
    # sinc(z) = sin(pi*z)/(pi*z); guard the z->0 limit
    val = tl.where(dist == 0.0, 1.0, tl.sin(arg) / arg)
    tl.store(out_ptr, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (1,)
        _dist_sinc_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

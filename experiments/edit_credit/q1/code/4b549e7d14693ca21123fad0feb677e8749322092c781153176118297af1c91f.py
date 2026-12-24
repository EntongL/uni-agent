import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr,
                      n_elements,
                      BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
    for start in range(0, n_elements, BLOCK_SIZE):
        c = start + offs
        mask = c < n_elements
        xv = tl.load(x_ptr + c, mask=mask, other=0.0)
        yv = tl.load(y_ptr + c, mask=mask, other=0.0)
        d = xv.to(tl.float64) - yv.to(tl.float64)
        acc += d * d
    ss = tl.sum(acc)
    dist = tl.sqrt(ss)
    pi = tl.constexpr(3.14159265358979323846264338327950288)
    arg = pi * dist
    val = tl.where(dist == 0.0, 1.0, tl.sin(arg) / arg)
    tl.store(out_ptr, val.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _dist_sinc_kernel[(1,)](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    diff = xv - yv
    ssq = tl.sum(diff * diff)
    dist = tl.sqrt(ssq)
    pi = 3.141592653589793
    pi_dist = pi * dist
    # sinc(d) = sin(pi*d)/(pi*d); at d=0 -> 1.0
    sinc = tl.where(pi_dist == 0.0, 1.0, tl.sin(pi_dist) / pi_dist)
    tl.store(out_ptr, sinc)


def _launch(x, y):
    n = x.numel()
    out = torch.empty((), dtype=x.dtype, device=x.device)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _dist_sinc_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return _launch(x, y)

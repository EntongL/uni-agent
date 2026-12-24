import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # torch.dist(x, y) = L2 norm of the flattened (x - y); result = torch.sinc(d).
    # sinc(d) = sin(pi*d)/(pi*d), 1 at d=0.
    #
    # Faithful single-program fp32 reduction over the whole flattened tensor. One
    # program loads all n elements (BLOCK_SIZE >= n) and reduces the squared
    # differences with tl.sum in the device's native (tree) fp32 order, exactly
    # mirroring how torch.dist reduces on this accelerator. The sinc of the fp32
    # distance is then computed and stored as a scalar.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    diff = xv - yv
    ssq = tl.sum(diff * diff)
    dist = tl.sqrt(ssq)
    pi = 3.141592653589793
    pi_dist = pi * dist
    sinc = tl.where(pi_dist == 0.0, 1.0, tl.sin(pi_dist) / pi_dist)
    tl.store(out_ptr, sinc)


def _launch(x, y):
    n = x.numel()
    out = torch.empty((), dtype=x.dtype, device=x.device)
    # Single program covering the whole tensor: the reduction order is the
    # accelerator's native fp32 tree over all n leaves.
    BLOCK_SIZE = triton.next_power_of_2(n)
    grid = (1,)
    _dist_sinc_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return _launch(x, y)

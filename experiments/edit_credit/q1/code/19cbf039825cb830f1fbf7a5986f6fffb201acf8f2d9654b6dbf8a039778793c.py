import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    # Single-program kernel over one flattened 1-D tile.
    #
    # 1) Elementwise part: each lane reads x[i] and y[i], subtracts, and
    #    squares, giving per-element (x - y)^2 contributions.
    # 2) Reduction part: tl.sum folds the per-element contributions into the
    #    scalar L2 distance dist(x, y) = sqrt(sum((x-y)^2)).
    # 3) Scalar part: sinc(z) = sin(pi*z)/(pi*z), with the removable
    #    singularity at z=0 handled as sinc(0) = 1.
    # 4) Store part: the resulting scalar is written to the output tile.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = xv - yv
    sq = d * d
    dist = tl.sqrt(tl.sum(sq))
    pi = 3.14159265358979323846264338327950288
    z = pi * dist
    nz = tl.where(dist == 0.0, 1.0, z)
    result = tl.sin(z) / nz
    result = tl.where(dist == 0.0, 1.0, result)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        n_elem = x.numel()
        BLOCK_SIZE = max(triton.next_power_of_2(n_elem), 16)
        _dist_sinc_kernel[(1,)](x, y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)

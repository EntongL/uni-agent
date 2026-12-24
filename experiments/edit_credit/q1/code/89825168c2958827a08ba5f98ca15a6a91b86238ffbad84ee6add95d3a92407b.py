import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_max_kernel(x_ptr, y_ptr, out_ptr, N, dim, BLOCK_N: tl.constexpr):
    # Each program handles one row of the batch (index i in [0, N)).
    i = tl.program_id(0)
    base = i * dim
    offs = tl.arange(0, BLOCK_N)
    mask = offs < dim
    xv = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + base + offs, mask=mask, other=0.0)
    dot = tl.sum(xv * yv)
    nx = tl.sqrt(tl.sum(xv * xv))
    ny = tl.sqrt(tl.sum(yv * yv))
    denom = nx * ny
    cos = tl.where(denom > 0, dot / denom, 0.0)
    tl.atomic_max(out_ptr, cos)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        out = torch.zeros(1, dtype=x.dtype, device=x.device)
        x = x.contiguous()
        y = y.contiguous()
        N = x.shape[0]
        dim = x.shape[1]
        BLOCK_N = triton.next_power_of_2(dim)
        _cosine_max_kernel[(N,)](x, y, out, N, dim, BLOCK_N=BLOCK_N)
        return out[0]

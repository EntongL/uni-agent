import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.ceil(x)
    x = tl.where(mask, x, 1.0)
    p = tl.prod(x, axis=0)
    tl.store(out_ptr + row, p)


def _ceil_prod(x, N):
    BLOCK_SIZE = triton.next_power_of_2(N)
    out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
    _ceil_prod_kernel[(x.shape[0],)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.dim() != 2:
            raise NotImplementedError("expected a 2D input")
        N = x.shape[1]
        if N == 0:
            return torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        return _ceil_prod(x, N)

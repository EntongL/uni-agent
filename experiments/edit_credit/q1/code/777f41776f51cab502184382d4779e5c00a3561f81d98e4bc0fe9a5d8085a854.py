import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    m = tl.min(x)
    tl.store(Y + pid, m)


@triton.jit
def _scalar_reduce_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    m = tl.min(x)
    tl.store(Y, m)


def _min_of(x):
    x = x.contiguous()
    numel = x.numel()
    BLOCK_SIZE = 1024
    if numel <= BLOCK_SIZE:
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _scalar_reduce_kernel[(1,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
    nprogs = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    partials = torch.empty(nprogs, dtype=x.dtype, device=x.device)
    _min_kernel[(nprogs,)](x, partials, numel, BLOCK_SIZE=BLOCK_SIZE)
    out = torch.empty((), dtype=x.dtype, device=x.device)
    _scalar_reduce_kernel[(1,)](partials, out, nprogs, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        mn = _min_of(x)
        rad_value = mn * (3.141592653589793 / 180.0)
        new_value = rad_value / self.reduction_ratio
        return new_value

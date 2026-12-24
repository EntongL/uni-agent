import torch
import triton
import triton.language as tl


@triton.jit
def _min_reduce_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    m = tl.min(x)
    tl.store(out_ptr + pid, m)


@triton.jit
def _final_scalar_kernel(partials_ptr, out_ptr, npart, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < npart
    vals = tl.load(partials_ptr + offs, mask=mask, other=float("inf"))
    m = tl.min(vals)
    rad = m * (3.141592653589793 / 180.0)
    res = rad / reduction_ratio
    tl.store(out_ptr, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1028
        npart = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        if npart == 1:
            _min_reduce_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        else:
            partials = torch.empty(npart, device=x.device, dtype=x.dtype)
            _min_reduce_kernel[(npart,)](x, partials, N, BLOCK_SIZE=BLOCK_SIZE)
            PB = 1024
            if npart > PB:
                PB = PB * ((npart + PB - 1) // PB)
            _final_scalar_kernel[(1,)](partials, out, npart, self.reduction_ratio, BLOCK_SIZE=PB)
        return out

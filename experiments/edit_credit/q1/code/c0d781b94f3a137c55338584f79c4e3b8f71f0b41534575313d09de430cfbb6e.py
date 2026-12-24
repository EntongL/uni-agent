import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(x_ptr, out_ptr, n, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    m = tl.min(vals)
    rad = m * (3.14159265358979323846 / 180.0)
    tl.store(out_ptr, rad / reduction_ratio)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        n = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _min_deg2rad_kernel[(1,)](x, out, n, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(x_ptr, out_ptr, reduction_ratio, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    mn = tl.min(vals)
    rad = mn * 0.017453292519943295
    result = rad / reduction_ratio
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _min_deg2rad_kernel[(1,)](x, out, self.reduction_ratio, x.shape[0], BLOCK_SIZE=256)
        return out

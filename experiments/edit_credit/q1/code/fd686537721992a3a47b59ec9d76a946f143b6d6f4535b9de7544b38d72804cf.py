import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(x_ptr, out_ptr, n_elements, ratio, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    m = tl.min(vals, 0)
    r = tl.full((), 1, tl.float32) * ratio
    val = (m * (3.14159265358979323846 / 180.0)) / r
    tl.store(out_ptr, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device
        ratio = float(self.reduction_ratio)
        out = torch.empty((), device=dev, dtype=x.dtype)
        BLOCK_SIZE = 256
        _min_deg2rad_kernel[(1,)](x, out, n, ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out

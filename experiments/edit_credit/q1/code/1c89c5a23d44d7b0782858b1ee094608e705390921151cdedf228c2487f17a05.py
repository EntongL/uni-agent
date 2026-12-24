import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_kernel(x_ptr, out_ptr, N, ratio, DEG2RAD,
                   BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    msk = offs < N
    x = tl.load(x_ptr + offs, mask=msk, other=0.0)
    x = tl.where(msk, x, 3.4028234663852886e38)
    m = tl.min(x)
    r = m * DEG2RAD
    r = r / ratio
    tl.store(out_ptr, r)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio
        self.block_size = _next_pow2(input_size)
        self.deg2rad = 3.14159265358979323846 / 180.0

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _reduce_kernel[(1,)](x, out, x.numel(), float(self.reduction_ratio),
                             self.deg2rad, BLOCK_SIZE=self.block_size)
        return out

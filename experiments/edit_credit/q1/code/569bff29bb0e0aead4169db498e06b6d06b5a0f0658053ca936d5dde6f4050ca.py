import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_kernel(x_ptr, out_ptr, N, ratio, DEG2RAD, OTHER,
                   BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs, mask=offs < N, other=OTHER)
    m = tl.min(x)
    r = m * DEG2RAD
    r = r / ratio
    tl.store(out_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        ratio = float(self.reduction_ratio)
        deg2rad = 3.14159265358979323846 / 180.0
        other = 3.4028234663852886e38 / max(ratio, 1e-30) / deg2rad
        B = 1024
        while N > B:
            B *= 2
        _reduce_kernel[(1,)](x, out, N, ratio, deg2rad, other,
                             BLOCK_SIZE=B)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(x_ptr, out_ptr, N, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    base = tl.arange(0, BLOCK_SIZE)
    acc = float("inf")
    step = BLOCK_SIZE
    while base[0] < N:
        mask = base < N
        x = tl.load(x_ptr + base, mask=mask, other=float("inf"))
        acc = tl.minimum(acc, tl.min(x, 0))
        base = base + step
    m = acc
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
        BLOCK_SIZE = 1024
        _min_deg2rad_kernel[(1,)](x, out, N, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out

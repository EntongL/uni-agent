import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(x_ptr, out_ptr, N, RATIO, BLOCK_SIZE: tl.constexpr):
    # single persistent program: loop over the whole tensor and keep a global min
    m = float("inf")
    base = 0
    while base < N:
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
        m = tl.minimum(m, tl.min(x))
        base += BLOCK_SIZE
    rad = m * (3.14159265358979323846264338327950288 / 180.0)
    val = rad / RATIO
    tl.store(out_ptr, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        N = x.numel()
        BLOCK_SIZE = 1024
        _min_deg2rad_kernel[(1,)](x, out, N, float(self.reduction_ratio), BLOCK_SIZE=BLOCK_SIZE)
        return out

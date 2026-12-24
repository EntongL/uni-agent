import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, Out, N, ratio, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the whole tensor to its elementwise minimum,
    # converts it with deg2rad (pi/180), divides by reduction_ratio and stores
    # the resulting scalar. Tiles of BLOCK_SIZE are looped so any size works.
    mn = float("inf")
    base = 0
    while base < N:
        offs = base + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + offs, mask=offs < N, other=float("inf"))
        mn = tl.minimum(mn, tl.min(x, 0))
        base += BLOCK_SIZE
    rad = mn * 0.017453292519943295  # pi / 180
    tl.store(Out, rad / ratio)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = float(reduction_ratio)

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _min_deg2rad_kernel[(1,)](x, out, n, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out

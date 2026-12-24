import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the whole tensor to its minimum, then applies
    # deg2rad(min) / reduction_ratio and stores the scalar result.
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((), float('inf'), tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        mask = (start + offs) < N
        vals = tl.load(X + start + offs, mask=mask, other=float('inf'))
        acc = tl.minimum(acc, tl.min(vals))
    # deg2rad: multiply by pi/180
    rad = acc * (3.141592653589793 / 180.0)
    tl.store(OUT, rad)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        N = x.numel()
        # Choose a block size that covers the tensor in one pass when small.
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _min_deg2rad_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out / self.reduction_ratio


def get_inputs():
    input_size = 100
    x = torch.randn(input_size)
    return [x]


def get_init_inputs():
    input_size = 100
    reduction_ratio = 5.0
    return [input_size, reduction_ratio]

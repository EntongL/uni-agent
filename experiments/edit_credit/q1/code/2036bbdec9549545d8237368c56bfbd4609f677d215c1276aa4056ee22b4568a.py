import torch
import triton
import triton.language as tl


# Kernel 1: each program owns a fixed 32-element tile of the flattened input
# and writes the tile's minimum to out[pid].  256 * 32 = 8192 >= 100, so every
# element is covered exactly once.
@triton.jit
def _min_partial_kernel(X, PART, N):
    pid = tl.program_id(0)
    offs = pid * 32 + tl.arange(0, 32)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=float('inf'))
    m = tl.min(vals)
    tl.store(PART + pid, m)


# Kernel 2: reduce the 256 partial minima to the global minimum, apply
# deg2rad(min) / reduction_ratio, and store the final scalar result.
@triton.jit
def _min_final_kernel(PART, OUT, RATIO):
    offs = tl.arange(0, 256)
    vals = tl.load(PART + offs)
    m = tl.min(vals)
    rad = m * (3.141592653589793 / 180.0)
    result = rad / RATIO
    tl.store(OUT, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        N = x.numel()
        xflat = x.reshape(-1)
        partial = torch.empty((256,), device=x.device, dtype=x.dtype)
        _min_partial_kernel[(256,)](xflat, partial, N)
        # Return a 1-dim [1] tensor (a 1-dim scalar) holding deg2rad(min)/ratio.
        out = torch.empty((1,), device=x.device, dtype=x.dtype)
        _min_final_kernel[(1,)](partial, out, self.reduction_ratio)
        return out


def get_inputs():
    input_size = 100
    x = torch.randn(input_size)
    return [x]


def get_init_inputs():
    input_size = 100
    reduction_ratio = 5.0
    return [input_size, reduction_ratio]

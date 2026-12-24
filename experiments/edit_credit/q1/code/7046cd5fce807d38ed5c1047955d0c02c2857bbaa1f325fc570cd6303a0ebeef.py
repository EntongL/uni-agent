import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Per-program max over the flat contiguous tensor.
#   The `total` contiguous elements are split into `progs` 1-D tiles of
#   `BLOCK` elements. Each program loads one tile with a single tl.arange
#   vector, reduces it to a scalar with tl.max, and stores that scalar to
#   gmax[prog]. The host then folds the tiny [progs] vector into one global
#   scalar (x_max = gmax.max()) and feeds it to the scale kernel.
# ----------------------------------------------------------------------------
@triton.jit
def _prog_max_kernel(x_ptr, gmax_ptr, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    offs = p * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + offs)
    tl.store(gmax_ptr + p, tl.max(vals))


# ----------------------------------------------------------------------------
# y = x * gmax, tiled over the flat contiguous tensor.
# ----------------------------------------------------------------------------
@triton.jit
def _scale_mul_kernel(x_ptr, y_ptr, x_max, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    offs = p * BLOCK + tl.arange(0, BLOCK)
    gm = tl.load(x_max)
    vals = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, vals * gm)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, dims=None, scaling_factor=None):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        dev = x.device
        dtype = x.dtype

        y = torch.empty_like(x)

        BLOCK = _next_pow2(total)
        progs = total // BLOCK
        gmax = torch.empty((progs,), device=dev, dtype=dtype)
        _prog_max_kernel[(progs,)](x, gmax, BLOCK=BLOCK)

        x_max = gmax.max().reshape(1)          # global scalar over the tensor
        _scale_mul_kernel[(progs,)](x, y, x_max, BLOCK=BLOCK)
        return y

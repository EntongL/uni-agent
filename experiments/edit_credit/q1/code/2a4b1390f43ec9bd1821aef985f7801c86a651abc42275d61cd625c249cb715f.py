import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(
    x_ptr,
    out_ptr,
    input_size,
    height,
    width,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    i = row // height
    j = row % height

    base = row * width
    acc1 = tl.zeros((TILE,), dtype=x_ptr.dtype.element_ty)
    acc2 = tl.zeros((TILE,), dtype=x_ptr.dtype.element_ty)
    for s in range(input_size):
        offs = tl.arange(0, TILE)
        mask = offs < width
        v = tl.load(x_ptr + s * height * width + base + offs, mask=mask)
        acc1 += v
        acc2 += v * v

    mean = acc1 / input_size
    var = (acc2 / input_size - mean * mean).to(x_ptr.dtype.element_ty)
    std = tl.sqrt(var)
    scale = std * std

    offs = tl.arange(0, TILE)
    mask = offs < width
    x0 = tl.load(x_ptr + base + offs, mask=mask)
    res = std + scale * x0
    tl.store(out_ptr + base + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        batch_size, input_size, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK = 1024
        if width > BLOCK:
            BLOCK = triton.next_power_of_2(width)
        grid = (batch_size * height,)
        _std_addcmul_kernel[grid](
            x, out, input_size, height, width, TILE=BLOCK
        )
        return out

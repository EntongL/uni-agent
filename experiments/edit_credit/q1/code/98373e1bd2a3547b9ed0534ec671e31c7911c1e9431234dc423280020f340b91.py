import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    half,      # in_channels (half of the 2*in_channels split dim)
    h,         # height
    w,         # width
    total,     # total output elements
    BLOCK: tl.constexpr,
):
    # Each program processes a contiguous chunk of the flattened output tensor.
    # Loop over tiles so a fixed grid covers the whole output.
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        # Output is [batch, 2*half, h, w]; channel 0..half-1 from x1, half..2*half-1 from x2.
        batch = n // (2 * half * h * w)
        rem = n % (2 * half * h * w)
        oc = rem // (h * w)
        hw = rem % (h * w)
        from_x2 = oc >= half
        src_c = tl.where(from_x2, oc - half, oc)
        src_base = (batch * (2 * half) + src_c) * (h * w) + hw
        a = tl.load(x1_ptr + src_base, mask=mask, other=0.0)
        b = tl.load(x2_ptr + src_base + half * h * w, mask=mask, other=0.0)
        out = a * tl.sigmoid(b)
        tl.store(out_ptr + n, out, mask=mask)


def _glu_cat(x1, x2, dim):
    # Inputs: [batch, 2*half, ...]; GLU(dim) splits dim in half.
    shape = x1.shape
    half = shape[dim] // 2
    # Output has the same shape as inputs (GLU halves dim, concat restores it).
    out = torch.empty(shape, dtype=x1.dtype, device=x1.device)
    total = out.numel()

    # Compute leading / trailing strides for the dim dimension.
    # Shape: [batch, 2*half, height, width]
    batch, two_half, height, width = shape
    hw = height * width

    BLOCK = 1024
    grid = (256,)
    _glu_cat_kernel[grid](
        x1, x2, out, half, height, width, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, dim: int):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return _glu_cat(x1, x2, self.dim)

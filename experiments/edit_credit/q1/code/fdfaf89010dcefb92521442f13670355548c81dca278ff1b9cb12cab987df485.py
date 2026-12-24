import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_cat_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    half,        # in_channels: half of the GLU split dim (dim=1)
    hw,          # height * width
    total,       # total output elements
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
        # Output layout: [batch, 2*half, hw]; channel 0..half-1 from x1, half..2*half-1 from x2.
        two_half_hw = 2 * half * hw
        batch = n // two_half_hw
        rem = n % two_half_hw
        oc = rem // hw
        hwi = rem % hw
        from_x2 = oc >= half
        src_c = tl.where(from_x2, oc - half, oc)
        # Source base within a single input tensor (layout [batch, 2*half, hw]).
        src_base = batch * (2 * half) * hw + src_c * hw + hwi
        b_off = src_base + half * hw
        # GLU: a = first half element, b = second half element (offset half*hw).
        a1 = tl.load(x1_ptr + src_base, mask=mask, other=0.0)
        b1 = tl.load(x1_ptr + b_off, mask=mask, other=0.0)
        a2 = tl.load(x2_ptr + src_base, mask=mask, other=0.0)
        b2 = tl.load(x2_ptr + b_off, mask=mask, other=0.0)
        a = tl.where(from_x2, a2, a1)
        b = tl.where(from_x2, b2, b1)
        out = a * tl.sigmoid(b)
        tl.store(out_ptr + n, out, mask=mask)


def _glu_cat(x1, x2, dim):
    shape = x1.shape
    half = shape[dim] // 2
    out = torch.empty(shape, dtype=x1.dtype, device=x1.device)
    total = out.numel()
    height, width = shape[2], shape[3]
    hw = height * width

    BLOCK = 1024
    grid = (256,)
    _glu_cat_kernel[grid](
        x1, x2, out, half, hw, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, dim: int):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.dim = dim

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return _glu_cat(x1, x2, self.dim)

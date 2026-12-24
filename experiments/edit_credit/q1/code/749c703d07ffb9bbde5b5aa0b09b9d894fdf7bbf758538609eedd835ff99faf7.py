import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(
    x_ptr, out_ptr,
    n_hw,
    mask_value, max_value,
):
    # Each program handles one (batch, channel) plane of size n_hw = h*w.
    plane = tl.program_id(0)
    block = tl.program_id(1)

    base = plane * n_hw
    # First pass: compute amax over the whole plane.
    amax = tl.full([1], float('-inf'), dtype=tl.float32)
    # Loop over the plane in 128-wide tiles to find global max.
    num_blocks = tl.num_programs(1)
    for i in range(block, n_hw, num_blocks):
        offs = base + i + tl.arange(0, 128)
        m = tl.arange(0, 128) < (n_hw - i)
        v = tl.load(x_ptr + offs, mask=m)
        amax = tl.maximum(amax, tl.max(v, axis=0))
    # Second pass: write masked fill.
    for i in range(block, n_hw, num_blocks):
        offs = base + i + tl.arange(0, 128)
        m = tl.arange(0, 128) < (n_hw - i)
        v = tl.load(x_ptr + offs, mask=m)
        filled = tl.where(v > amax * max_value, mask_value, v)
        tl.store(out_ptr + offs, filled, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.input_dim = input_dim
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        batch, c, h, w = x.shape
        n_hw = h * w
        planes = batch * c
        num_blocks = 2
        _amax_masked_fill_kernel[(planes, num_blocks)](
            x, out,
            n_hw,
            self.mask_value, self.max_value,
        )
        return out

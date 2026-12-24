import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, I0, I2, I3, MID: tl.constexpr, BLOCK: tl.constexpr):
    # x: (I0, MID, I2, I3) contiguous.  Reduce min over dim=1 -> (I0, I2, I3).
    # Each program handles one (i0, i2) slab: the MID contiguous rows of I3,
    # i.e. the contiguous block x[i0, :, i2, :].
    i0 = tl.program_id(0)
    i2 = tl.program_id(1)
    base = (i0 * I2 + i2) * (MID * I3)
    block_offs = tl.arange(0, BLOCK)
    row = block_offs // I3
    col = block_offs % I3
    x = tl.load(x_ptr + base + block_offs)
    m = tl.min(x)
    tl.store(out_ptr + (i0 * I2 + i2) * I3 + row * I3 + col, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        I0, MID, I2, I3 = shape
        out = torch.empty((I0, I2, I3), device=x.device, dtype=x.dtype)
        grid = (I0, I2)
        _min_mul_kernel[grid](x, out, I0, I2, I3, MID=MID, BLOCK=MID * I3)
        return out

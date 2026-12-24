import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, I2, I3, MID: tl.constexpr, BLOCK_I3: tl.constexpr):
    # x shape: (I0, MID, I2, I3); reduce min over dim=1 -> (I0, I2, I3)
    i0 = tl.program_id(0)
    i2 = tl.program_id(1)
    m_offs = tl.arange(0, MID)
    i3_offs = tl.arange(0, BLOCK_I3)
    mask3 = i3_offs < I3
    ptr = x_ptr + (i0 * I2 + i2) * (MID * I3) + m_offs[:, None] * I3 + i3_offs[None, :]
    vals = tl.load(ptr, mask=mask3[None, :], other=float('inf'))
    m = tl.min(vals, axis=0)
    tl.store(out_ptr + (i0 * I2 + i2) * I3 + i3_offs, m * m, mask=mask3)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        I0, MID, I2, I3 = shape
        out = torch.empty((I0, I2, I3), device=x.device, dtype=x.dtype)
        grid = (I0, I2)
        _min_mul_kernel[grid](x, out, I2, I3, MID, BLOCK_I3=32)
        return out

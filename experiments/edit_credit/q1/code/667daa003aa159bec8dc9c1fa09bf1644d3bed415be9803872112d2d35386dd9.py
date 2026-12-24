import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, I0, I2, I3, MID, BLOCK_M: tl.constexpr):
    # x shape: (I0, MID, I2, I3); reduce min over dim=1 -> (I0, I2, I3)
    i0 = tl.program_id(0)
    i2 = tl.program_id(1)
    i3 = tl.program_id(2)
    base = (i0 * I2 + i2) * I3 + i3
    m = float('inf')
    for s in range(0, MID, BLOCK_M):
        offs = s + tl.arange(0, BLOCK_M)
        mask = offs < MID
        ptr = base + offs * (I2 * I3)
        vals = tl.load(x_ptr + ptr, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals))
    tl.store(out_ptr + (i0 * I2 + i2) * I3 + i3, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        I0, MID, I2, I3 = shape
        out = torch.empty((I0, I2, I3), device=x.device, dtype=x.dtype)
        grid = (I0, I2, I3)
        _min_mul_kernel[grid](x, out, I0, I2, I3, MID, BLOCK_M=16)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _clip_addcmul_kernel(x_ptr, y_ptr, z_ptr, out_ptr, cols,
                          limit, value, BC: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * cols
    y_row = y_ptr + row * cols
    z_row = z_ptr + row * cols
    out_row = out_ptr + row * cols
    for start in range(0, cols, BC):
        cols_off = start + tl.arange(0, BC)
        mask = cols_off < cols
        x = tl.load(x_row + cols_off, mask=mask)
        y = tl.load(y_row + cols_off, mask=mask)
        z = tl.load(z_row + cols_off, mask=mask)
        x = tl.minimum(x, limit)
        out = y + value * x * z
        tl.store(out_row + cols_off, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, limit, value, alpha):
        super(ModelNew, self).__init__()
        self.limit = float(limit)
        self.value = float(value)
        self.alpha = float(alpha)

    def forward(self, x, y, z):
        out = torch.empty_like(y)
        rows, cols = x.shape
        BC = 128
        grid = (rows, (cols + BC - 1) // BC)
        _clip_addcmul_kernel[grid](
            x, y, z, out, cols,
            self.limit, self.value,
            BC=BC,
        )
        return out

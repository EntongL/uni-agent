import torch
import triton
import triton.language as tl


@triton.jit
def _rem_eq_fill_kernel(x_ptr, out_ptr, n_elements, dv_val, mv_val,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xr = tl.load(x_ptr + offs, mask=mask)
    xf = xr.to(tl.float32)
    # dv_val / mv_val arrive as fp32 scalars from Python floats.
    # torch.remainder(x, d) = x - floor(x / d) * d   (mathematical mod)
    r = xf - tl.floor(xf / dv_val) * dv_val
    eq = (r == mv_val)
    out = tl.where(eq, tl.zeros((), dtype=xf.dtype), r)
    tl.store(out_ptr + offs, out.to(xr.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = float(divide_by)
        self.mask_value = float(mask_value)

    def forward(self, x):
        xr = x.contiguous()
        n = xr.numel()
        out = torch.empty_like(xr)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _rem_eq_fill_kernel[grid](xr, out, n,
                                  self.divide_by, self.mask_value,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out.view(xr.shape)

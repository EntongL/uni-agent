import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(
    x_ptr,
    out_ptr,
    C,
    mask_value,
    max_value,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    # Each program handles one (batch, channel) row of length C.
    base = row * C
    # Compute amax over the whole row.
    amax = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        vals = tl.load(x_ptr + base + offs, mask=mask)
        amax = tl.maximum(amax, tl.max(vals))
    thr = amax * max_value
    # Write out with masked fill.
    for start in range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        vals = tl.load(x_ptr + base + offs, mask=mask)
        result = tl.where(vals > thr, mask_value, vals)
        tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.input_dim = input_dim
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        C = x.shape[2] * x.shape[3]
        grid = (batch * self.input_dim,)
        _amax_masked_fill_kernel[grid](
            x,
            out,
            C,
            self.mask_value,
            self.max_value,
            BLOCK_C=1024,
        )
        return out

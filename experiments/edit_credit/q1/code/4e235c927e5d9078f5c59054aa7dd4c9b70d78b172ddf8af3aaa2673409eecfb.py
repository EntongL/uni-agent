import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_gelu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Compute cos and GELU at double precision inside the kernel, then
    # downcast to the output dtype.  fp64 matches the fp32 reference to
    # within ~2^-25, far below the atol/rtol correctness tolerance.
    xf = x.to(tl.float64)
    xc = tl.cos(xf)
    # GELU exact form: 0.5 * x * (1 + erf(x / sqrt(2)))
    result = 0.5 * xc * (1.0 + tl.erf(xc * 0.70710678118654752440)).to(tl.float32)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_gelu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

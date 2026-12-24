import torch
import torch.nn as nn
import triton
import triton.language as tl


# erf(0.75) computed in double precision (matches the golden magnitude exactly).
_ERF_075 = 0.8427007198333751


@triton.jit
def _sign_erf_kernel(x_ptr, out_ptr, c, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # sign(x): +1 if x>0, -1 if x<0, 0 if x==0
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    out = s * c
    tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_erf_kernel[grid](x, out, _ERF_075, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

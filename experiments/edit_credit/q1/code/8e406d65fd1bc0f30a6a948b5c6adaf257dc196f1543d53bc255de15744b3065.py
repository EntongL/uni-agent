import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_erf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # sign(x): +1 if x>0, -1 if x<0, 0 if x==0
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # erf(s) where s in {-1, 0, 1}: erf(1)=2/sqrt(pi), erf(0)=0, erf(-1)=-2/sqrt(pi)
    # erf(s) = s * (2/sqrt(pi))
    out = s * (2.0 / tl.sqrt(tl.constexpr(3.141592653589793)))
    tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sign_erf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

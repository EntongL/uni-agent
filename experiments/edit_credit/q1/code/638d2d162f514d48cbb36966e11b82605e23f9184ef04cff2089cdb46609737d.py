import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fmod_eq_kernel(x_ptr, out_ptr, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    q = tl.floor(x / divisor)
    remainder = x - q * divisor
    result = remainder == 0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fmod_eq_kernel[grid](x, out, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

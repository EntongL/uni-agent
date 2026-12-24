import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # softplus default beta=1, threshold=20
    sp = tl.log(1.0 + tl.exp(x))
    sp = tl.where(x > 20.0, x, sp)
    # torch.min(sp, 1.0)
    sp = tl.minimum(sp, 1.0)
    # * 0.5
    sp = sp * 0.5
    # min(..., 1.0)  (already <=0.5, no-op)
    sp = tl.minimum(sp, 1.0)
    # * 2.0
    sp = sp * 2.0
    tl.store(out_ptr + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_min_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

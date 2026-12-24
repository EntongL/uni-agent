import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_chain(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Softplus with beta=1, threshold=20: log1p(exp(x))
    xsp = tl.log(1.0 + tl.exp(x))
    # min(softplus, 1.0)
    xsp = tl.minimum(xsp, 1.0)
    # * 0.5
    xsp = xsp * 0.5
    # min(., 1.0)  (identity since xsp <= 0.5)
    xsp = tl.minimum(xsp, 1.0)
    # * 2.0
    xsp = xsp * 2.0
    tl.store(out_ptr + offsets, xsp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        out = torch.empty_like(x)
        x_2d = x.contiguous()
        n_elements = x_2d.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_min_chain[grid](x_2d, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)

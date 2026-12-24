import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    # softplus(x) = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))

    # x = min(sp, 1.0)
    sp = tl.minimum(sp, 1.0)
    # x = x * 0.5
    sp = sp * 0.5
    # x = min(x, 1.0)
    sp = tl.minimum(sp, 1.0)
    # x = x * 2.0
    sp = sp * 2.0

    tl.store(out_ptr + offsets, sp, mask=mask)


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

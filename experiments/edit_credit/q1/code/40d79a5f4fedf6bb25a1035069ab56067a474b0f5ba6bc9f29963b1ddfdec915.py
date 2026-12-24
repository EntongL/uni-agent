import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _full_like_maximum_log2_kernel(x_ptr, out_ptr, n_elements, max_value, log_base,
                                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # full_like(x, max_value) -> scalar max_value broadcast over every element
    capped = tl.maximum(x, max_value)
    # torch.log2(capped / log_base)
    y = capped / log_base
    res = tl.log2(y)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _full_like_maximum_log2_kernel[grid](
            x, out, n_elements, self.max_value, self.log_base,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

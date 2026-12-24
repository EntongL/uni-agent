import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, n_elements, max_value, log_base,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, max_value)
    y = tl.log2(x / log_base)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        x_flat = x.view(-1)
        out = torch.empty_like(x_flat)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_log2_kernel[grid](x_flat, out, n_elements, self.max_value,
                               self.log_base, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)

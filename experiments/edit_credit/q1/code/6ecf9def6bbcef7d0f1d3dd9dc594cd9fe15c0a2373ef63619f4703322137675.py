import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        result = (x > 0) & (x < 1)
        val = tl.where(result, 1.0, 0.0)
        out = tl.cos(val)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.view(-1, *self.input_shape)
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _logical_and_cos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

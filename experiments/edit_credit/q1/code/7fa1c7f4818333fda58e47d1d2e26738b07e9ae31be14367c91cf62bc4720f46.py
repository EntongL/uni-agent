import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        cond = (x > 0) & (x < 1)
        val = tl.where(cond, 1.0, 0.0)
        result = tl.cos(val.to(tl.float32))
        tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.view(-1, *self.input_shape)
        out = torch.empty_like(x_flat, dtype=torch.float32)
        n_elements = out.numel()
        BLOCK = 256
        grid = (256,)
        _logical_and_cos_kernel[grid](x_flat, out, n_elements, BLOCK=BLOCK)
        return out

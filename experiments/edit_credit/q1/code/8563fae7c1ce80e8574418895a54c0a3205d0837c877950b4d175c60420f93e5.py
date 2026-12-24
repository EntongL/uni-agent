import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elementwise_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        result = x * y / y
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        out = torch.empty_like(x_flat)
        BLOCK = 1024
        grid = (256,)
        _elementwise_kernel[grid](x_flat, y_flat, out, n_elements, BLOCK=BLOCK)
        return out.reshape(x.shape)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    start = tl.program_id(0)
    step = tl.num_programs(0)
    total = tl.zeros((), dtype=tl.float32)
    for base in range(start, n_elements, step):
        offs = base + tl.arange(0, block_size)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        xr = tl.maximum(x, 0.0)
        diff = xr - y
        total += tl.sum(diff * diff)
    tl.store(out_ptr, total / n_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        grid = (128,)
        _relu_mse_kernel[grid](x, y, out, n_elements, block_size=128)
        return out

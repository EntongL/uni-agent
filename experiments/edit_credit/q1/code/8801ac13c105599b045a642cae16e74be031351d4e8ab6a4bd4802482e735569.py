import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, stage, block_size: tl.constexpr):
    if stage == 0:
        pid = tl.program_id(0)
        offs = pid * block_size + tl.arange(0, block_size)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        xr = tl.maximum(x, 0.0)
        diff = xr - y
        partial = tl.sum(diff * diff)
        tl.atomic_add(out_ptr, partial)
    else:
        total = tl.load(out_ptr)
        tl.store(out_ptr, total / n_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        device = x.device
        n_elements = x.numel()
        out = torch.zeros((), device=device, dtype=x.dtype)
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _relu_mse_kernel[grid](x, y, out, n_elements, 0, block_size=block_size)
        _relu_mse_kernel[(1,)](x, y, out, n_elements, 1, block_size=block_size)
        return [out]

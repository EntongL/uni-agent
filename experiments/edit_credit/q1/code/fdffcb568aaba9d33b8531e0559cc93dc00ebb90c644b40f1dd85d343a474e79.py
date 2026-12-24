import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    xr = tl.maximum(x, 0.0)
    diff = xr - y
    tl.store(out_ptr + pid, tl.sum(diff * diff))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        device = x.device
        n_elements = x.numel()
        block_size = 128
        n_programs = triton.cdiv(n_elements, block_size)
        out = torch.empty(n_programs, device=device, dtype=x.dtype)
        _relu_mse_kernel[(n_programs,)](x, y, out, n_elements, block_size=block_size)
        return out

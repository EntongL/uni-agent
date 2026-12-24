import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    acc = tl.zeros((), dtype=tl.float32)
    for base in range(pid * block_size, n_elements, total * block_size):
        idx = base + tl.arange(0, block_size)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        xr = tl.maximum(x, 0.0)
        diff = xr - y
        acc += tl.sum(diff * diff)
    tl.store(out_ptr, acc / n_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        n = x.numel()
        block_size = 4096
        grid = (1, 1)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _relu_mse_kernel[grid](x, y, out, n, block_size=block_size)
        return out

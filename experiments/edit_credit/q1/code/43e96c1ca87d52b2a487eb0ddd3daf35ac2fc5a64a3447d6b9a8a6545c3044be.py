import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    offset = pid * block_size
    # loop tiles across the tensor using program stride
    for base in range(offset, n_elements, total * block_size):
        idx = base + tl.arange(0, block_size)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.load(y_ptr + idx, mask=mask)
        xr = tl.maximum(x, 0.0)
        diff = xr - y
        tl.store(out_ptr + idx, diff * diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        n = x.numel()
        block_size = 4096
        grid = (1, 1)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        # accumulate sum of squared differences
        diff2 = torch.empty(n, device=x.device, dtype=x.dtype)
        _relu_mse_kernel[grid](x, y, diff2, n, block_size=block_size)
        total = torch.sum(diff2)
        loss = total / n
        out = loss
        return out

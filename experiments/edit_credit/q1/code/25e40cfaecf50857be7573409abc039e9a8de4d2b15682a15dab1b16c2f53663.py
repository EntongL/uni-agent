import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(x_ptr, y_ptr, out_ptr, z_val, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    mn = tl.minimum(x, y)
    res = tl.log2(mn + z_val)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        if isinstance(z, torch.Tensor):
            z_val = z.detach().to(torch.float32).reshape(()).item()
        else:
            z_val = float(z)
        _min_log2_kernel[grid](x, y, out, z_val, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(X, Y, OUT, Z, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    m = tl.minimum(x, y)
    z = tl.load(Z)
    res = tl.log2(m + z)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        if isinstance(z, torch.Tensor):
            z = z.contiguous()
        else:
            z_t = torch.full((1,), float(z), device=x.device, dtype=x.dtype)
            z = z_t
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_log2_kernel[grid](x, y, out, z, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

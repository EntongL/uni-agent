import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(x_ptr, y_ptr, z_scalar, out_ptr,
                     numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    zval = tl.load(z_scalar)
    mn = tl.minimum(x, y)
    r = tl.log2(mn + zval)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        if numel == 0:
            return out
        # z scalar -> 0-d contiguous float32 tensor
        if not torch.is_tensor(z):
            z = torch.tensor(float(z), device=x.device, dtype=x.dtype)
        else:
            z = z.to(device=x.device, dtype=x.dtype).reshape(())
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _min_log2_kernel[grid](x, y, z, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out

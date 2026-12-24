import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_scalar64_kernel(x_ptr, y_ptr, out_ptr, z_val, numel, BLOCK_SIZE: tl.constexpr):
    # x,y fp32 device; scalar64 z reproduces torch.log2(min+pyfloat-z)->fp64 ref rounded fp32.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xf = tl.load(x_ptr + offs, mask=mask).to(tl.float64)
    yf = tl.load(y_ptr + offs, mask=mask).to(tl.float64)
    mn = tl.minimum(xf, yf)
    res = tl.log2(mn + z_val)
    tl.store(out_ptr + offs, res.to(tl.float32), mask=mask)


@triton.jit
def _min_log2_native_kernel(x_ptr, y_ptr, out_ptr, z_val, numel, BLOCK_SIZE: tl.constexpr):
    # z tensor-scalar / non-pyfloat / non-fp32-x: mirror reference fp32 elementwise semantics.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    mn = tl.minimum(x, y)
    res = tl.log2(mn + z_val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        xf = x.float().contiguous()
        yf = y.float().contiguous()
        numel = xf.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        if isinstance(z, float) and x.dtype in (torch.float32, torch.float64):
            zval = float(z)
            _min_log2_scalar64_kernel[grid](xf, yf, out, zval, numel, BLOCK_SIZE=BLOCK_SIZE)
        else:
            try:
                zval = float(z.detach().reshape(-1)[0].item()) if isinstance(z, torch.Tensor) else float(z)
            except Exception:
                zval = float(z)
            _min_log2_native_kernel[grid](xf, yf, out, zval, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out

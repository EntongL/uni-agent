import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_sign_scalar_kernel(x_ptr, out_ptr, x_size, BLOCK_SIZE: tl.constexpr):
    x_scalar = tl.load(x_ptr)
    # relu(x) then sign: positive -> 1, non-positive -> 0, in out element dtype
    res = tl.where(x_scalar > 0, 1, 0)
    res = res.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr, res)


@triton.jit
def _relu_sign_flat1d_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # relu(x) then sign(x): strictly-positive element -> 1, else 0
    res = tl.where(x > 0, 1, 0)
    res = res.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        if numel == 1:
            _relu_sign_scalar_kernel[(1,)](x, out, numel, BLOCK_SIZE=1)
        else:
            BLOCK_SIZE = 1024
            if numel <= BLOCK_SIZE:
                _relu_sign_flat1d_kernel[(1,)](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
            else:
                grid = (triton.cdiv(numel, BLOCK_SIZE),)
                _relu_sign_flat1d_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out

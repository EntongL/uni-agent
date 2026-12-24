import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, H: tl.constexpr, W: tl.constexpr):
    b = tl.program_id(0)
    w = tl.program_id(1)
    result = tl.zeros([1], dtype=x_ptr.dtype.element_ty)
    for i in range(H):
        val = tl.load(x_ptr + b * H * W + i * W + w)
        mish_val = val * tl.math.tanh(tl.log(1 + tl.exp(val)))
        result = result * mish_val
    tl.store(out_ptr + b * W + w, result)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[1], x.shape[3], device=x.device, dtype=x.dtype)
        H = x.shape[2]
        W = x.shape[3]
        grid = (x.shape[0], W)
        _mish_prod_kernel[grid](x, out, H, W)
        return out

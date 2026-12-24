import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference Model.forward):  out = relu(x) * weight
#   x      : [batch, in] float tensor
#   weight : scalar tensor (0-d), broadcast over every element of x
#   out    : same shape/dtype as x ;  out[i] = relu(x[i]) * weight
#
# Genuine elementwise pointwise op implemented in one fused Triton pass
# (no host-side torch.relu/mul collapse, no matmul).


@triton.jit
def _relu_scalar_mul_kernel(x_ptr, w_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # w_ptr points at the single broadcast scalar weight element.
    w = tl.load(w_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.maximum(xv, 0.0) * w.to(xv.dtype)   # ReLU then scale by broadcast scalar
    tl.store(out_ptr + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, weight):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        if n == 0:
            return out

        # Reference defines weight as a scalar tensor; hand its single element to the kernel.
        w0 = weight.reshape(-1)  # 0-d scalar tensor -> shape [1]
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _relu_scalar_mul_kernel[grid](xc, w0, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

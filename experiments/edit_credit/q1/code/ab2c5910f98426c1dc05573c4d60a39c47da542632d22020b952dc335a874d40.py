import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_sigmoid_kernel(X_ptr, Y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X_ptr + offs, mask=mask)
    # ceil elementwise
    xc = tl.ceil(x)
    # sigmoid(xc) = 1 / (1 + exp(-xc))
    # compute in float32 for stability
    xc_f = xc.to(tl.float32)
    exp_neg = tl.exp(-xc_f)
    y = 1.0 / (1.0 + exp_neg)
    y = y.to(Y_ptr.dtype.element_ty)
    tl.store(Y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y

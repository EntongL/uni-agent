import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_isinf_kernel(X_DIV, THRESH, OUT,
                      n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_DIV + offsets, mask=mask)
    # elementwise: out = isinf(x / divisor)  but divisor passed via tensor
    # We'll load divisor and threshold from scalar tensors
    res = tl.math.isinf(x)
    tl.store(OUT + offsets, res, mask=mask)


@triton.jit
def _div_isinf_full_kernel(X, DIV_SCALAR, OUT,
                           n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = x / DIV_SCALAR
    res = tl.math.isinf(y)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor, threshold):
        super().__init__()
        self.divisor = divisor
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        divisor_val = float(self.divisor)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x_2d = x.view(-1)
        out_2d = out.view(-1)
        n_elements = x_2d.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_isinf_full_kernel[grid](x_2d, divisor_val, out_2d,
                                     n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)

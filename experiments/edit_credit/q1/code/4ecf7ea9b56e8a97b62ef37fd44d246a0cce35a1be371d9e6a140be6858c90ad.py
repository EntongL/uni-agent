import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    INF = float('inf')
    res = (y == INF) | (y == -INF)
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
        x_flat = x.view(-1)
        out_flat = out.view(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _div_isinf_full_kernel[grid](x_flat, divisor_val, out_flat,
                                     n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x.shape)

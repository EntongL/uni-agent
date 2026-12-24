import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_leakyrelu_hardtanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # hardswish: x * relu6(x + 3) / 6
    hs = x * tl.maximum(tl.minimum(x + 3.0, 6.0), 0.0) / 6.0
    # leaky relu with negative_slope=0.3
    lr = tl.where(hs > 0, hs, 0.3 * hs)
    # hardtanh clamp to [-1, 1]
    result = tl.minimum(tl.maximum(lr, -1.0), 1.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _hardswish_leakyrelu_hardtanh_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

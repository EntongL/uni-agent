import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_clamp_kernel(x_ptr, out_ptr, n_elements, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, eps)
    y = tl.log(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, eps):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _log_clamp_kernel[grid](x, out, n_elements, self.eps, BLOCK=BLOCK)
        return out

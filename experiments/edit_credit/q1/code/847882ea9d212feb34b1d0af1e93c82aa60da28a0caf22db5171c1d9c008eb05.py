import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_flat = x.reshape(-1)
        out = torch.empty(x_flat.shape, dtype=x_flat.dtype, device=x_flat.device)
        n = x_flat.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _flatten_softplus_kernel[grid](x_flat, out, n, BLOCK=BLOCK)
        return out

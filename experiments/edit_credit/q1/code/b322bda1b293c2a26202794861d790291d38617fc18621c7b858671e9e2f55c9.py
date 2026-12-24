import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)
    diff = x - y
    loss = tl.sum(diff * diff) / N
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _relu_mse_kernel[grid](x, y, out, n, BLOCK=block)
        return out

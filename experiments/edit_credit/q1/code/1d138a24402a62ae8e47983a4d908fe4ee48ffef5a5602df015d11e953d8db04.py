import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    offs = tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    term = x * xr + y * y - 2.0 * x * y
    acc = tl.zeros((), dtype=tl.float32)
    for i in range(0, block_size, 64):
        chunk = tl.reshape(term, (block_size // 64, 64))
        c = tl.sum(tl.max(tl.where(tl.arange(0, 64)[None, :] == i % 64, chunk, 0.0), axis=1))
        acc += c
    tl.store(out_ptr, acc / n_elements)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elements = x.numel()
        grid = (1,)
        _relu_mse_kernel[grid](x, y, out, n_elements, block_size=8192)
        return out

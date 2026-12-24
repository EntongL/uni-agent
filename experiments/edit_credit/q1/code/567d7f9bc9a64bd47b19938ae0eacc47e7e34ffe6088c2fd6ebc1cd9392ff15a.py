import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        diff = x - y
        total += tl.sum(diff * diff, axis=0)
    tl.store(out_ptr, total)


def _launch(x, y, out):
    n_elements = x.numel()
    BLOCK = 1024
    grid = (1,)
    _relu_mse_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _launch(x, y, out)
        n = x.numel()
        loss = out / n
        return loss

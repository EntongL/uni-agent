import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_reset(counter_ptr):
    tl.store(counter_ptr, tl.zeros((), dtype=tl.float64))


@triton.jit
def _relu_mse_partial(x_ptr, y_ptr, counter_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    xr = tl.maximum(x, 0.0)
    diff = xr - y
    partial = tl.sum(diff * diff)
    tl.atomic_add(counter_ptr, partial.to(tl.float64))


@triton.jit
def _relu_mse_finalize(counter_ptr, out_ptr, n_elements):
    total = tl.load(counter_ptr)
    tl.store(out_ptr, (total / n_elements).to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._counter = None

    def forward(self, x, y):
        device = x.device
        n_elements = x.numel()
        if self._counter is None or self._counter.device != device:
            self._counter = torch.zeros(1, device=device, dtype=torch.float64)
        counter = self._counter
        out = torch.empty((), device=device, dtype=x.dtype)
        _relu_mse_reset[(1,)](counter)
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _relu_mse_partial[grid](x, y, counter, n_elements, block_size=block_size)
        _relu_mse_finalize[(1,)](counter, out, n_elements)
        return out

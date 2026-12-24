import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs)
        y = tl.load(y_ptr + offs)
        x = tl.maximum(x, 0.0)
        diff = x - y
        total += diff * diff
    loss = tl.sum(total) / N
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        n = x.numel()
        # Choose the largest power-of-two block (<= 8192) that divides n,
        # so the inner loop needs no masking.
        block = 1
        b = 1
        while b * 2 <= 8192 and n % (b * 2) == 0:
            b *= 2
        block = b
        _relu_mse_kernel[(1,)](x, y, out, n, BLOCK=block)
        return out

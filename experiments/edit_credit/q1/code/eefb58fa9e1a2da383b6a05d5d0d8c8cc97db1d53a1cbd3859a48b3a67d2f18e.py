import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # BLOCK is chosen to divide N exactly so no masking is required.
    total = tl.zeros((BLOCK,), dtype=tl.float64)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs).to(tl.float64)
        y = tl.load(y_ptr + offs).to(tl.float64)
        x = tl.maximum(x, 0.0)
        diff = x - y
        total += diff * diff
    loss = tl.sum(total) / N
    tl.store(out_ptr, loss.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        n = x.numel()
        # Use a block that divides common power-of-two sizes; fall back to a
        # masked path only if needed.
        block = 8192
        if n % block != 0:
            block = 1
            # find largest power-of-two divisor of n up to 8192
            b = 1
            while b * 2 <= 8192 and n % (b * 2) == 0:
                b *= 2
            block = b
        _relu_mse_kernel[(1,)](x, y, out, n, BLOCK=block)
        return out

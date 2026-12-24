import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for start in range(0, numel, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        diff = x - y
        total += tl.sum(diff * diff)
    result = total / numel
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        out = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        _relu_mse_kernel[(1,)](x, y, out, numel, BLOCK=BLOCK)
        return out[0]

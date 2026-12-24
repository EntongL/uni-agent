import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mse_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single program; loop over the tensor in BLOCK-sized tiles so the local
    # buffer stays small. Accumulate the full sum, then divide by N.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        x = tl.maximum(x, 0.0)
        diff = x - y
        total += tl.where(mask, diff * diff, 0.0)
    loss = tl.sum(total) / N
    tl.store(out_ptr, loss)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        n = x.numel()
        _relu_mse_kernel[(1,)](x, y, out, n, BLOCK=1024)
        return out

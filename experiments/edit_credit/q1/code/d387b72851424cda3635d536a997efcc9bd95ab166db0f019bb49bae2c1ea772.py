import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_rsqrt_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    xv = tl.load(x_ptr + offs, mask=mask, other=0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0)
    orv = (xv != 0) | (yv != 0)
    val = tl.rsqrt(orv.to(tl.float32))
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _logical_or_rsqrt_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out

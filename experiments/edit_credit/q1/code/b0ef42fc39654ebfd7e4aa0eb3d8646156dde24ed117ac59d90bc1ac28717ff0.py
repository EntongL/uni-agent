import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_one_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < numel
    v = tl.load(x_ptr + idx, mask=mask, other=0.0)
    tl.store(out_ptr + idx, v + 1.0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        numel = batch * height * width
        out = torch.empty((batch, height, width), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _add_one_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

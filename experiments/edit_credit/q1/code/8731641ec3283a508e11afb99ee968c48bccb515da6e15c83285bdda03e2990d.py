import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_log_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < numel
    v = tl.load(x_ptr + idx, mask=mask, other=0.0)
    r = tl.log(v + 1.0)
    tl.store(out_ptr + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _add_log_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

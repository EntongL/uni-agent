import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_rsqrt_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for offset in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0).to(tl.int32)
        y = tl.load(y_ptr + idx, mask=mask, other=0).to(tl.int32)
        logical = tl.maximum(x, y)
        val = logical.to(tl.float32)
        out = tl.rsqrt(val)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.float32)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _logical_or_rsqrt_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out

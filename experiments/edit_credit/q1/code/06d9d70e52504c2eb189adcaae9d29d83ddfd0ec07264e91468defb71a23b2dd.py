import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_rsqrt_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask).to(tl.float32)
        logical_or = tl.where((x != 0) | (y != 0), 1.0, 0.0)
        out = tl.math.rsqrt(logical_or)
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n = x.numel()
        BLOCK = 128
        grid = (min(256, triton.cdiv(n, BLOCK)),)
        _logical_or_rsqrt_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out

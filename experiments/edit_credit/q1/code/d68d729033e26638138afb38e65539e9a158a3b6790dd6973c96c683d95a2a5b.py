import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_rsqrt_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n, num * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n
        xv = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.int32)
        yv = tl.load(y_ptr + offs, mask=mask, other=0).to(tl.int32)
        orv = tl.where((xv | yv) != 0, 1.0, 0.0)
        rs = tl.math.rsqrt(orv)
        tl.store(out_ptr + offs, rs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        n = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK = 128
        grid = (256,)
        _logical_or_rsqrt_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out

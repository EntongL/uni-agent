import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_rsqrt_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0)
        y = tl.load(y_ptr + idx, mask=mask, other=0)
        # logical_or: any nonzero treated as true
        result = ((x != 0) | (y != 0)).to(tl.float32)
        out = tl.math.rsqrt(result)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.reshape(-1)
        y = y.reshape(-1)
        n = x.numel()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        BLOCK = 128
        grid = (256,)
        _logical_or_rsqrt_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out

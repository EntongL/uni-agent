import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _exp_view_as_real_kernel(input_ptr, output_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    per = total // nprog
    start = pid * per
    end = start + per
    for i in range(start, end, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < end
        real = tl.load(input_ptr + offs * 2, mask=mask, other=0.0)
        imag = tl.load(input_ptr + offs * 2 + 1, mask=mask, other=0.0)
        er = tl.exp(real)
        tl.store(output_ptr + offs * 2, er * tl.cos(imag), mask=mask)
        tl.store(output_ptr + offs * 2 + 1, er * tl.sin(imag), mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty(x.shape + (2,), dtype=torch.float32, device=x.device)
        xf = x.view(torch.float32)
        total = x.numel()
        _exp_view_as_real_kernel[(256,)](xf, out, total, BLOCK=4096)
        return out

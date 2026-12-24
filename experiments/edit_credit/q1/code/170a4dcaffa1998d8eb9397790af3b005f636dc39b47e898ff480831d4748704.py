import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=1.0)
        tl.store(out_ptr + offs, tl.log2(vals.to(tl.float32)), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _log2_kernel[grid](x, out, n, BLOCK=BLOCK, num_warps=4)
        return out.view(-1)

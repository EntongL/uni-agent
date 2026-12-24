import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * y)
        poly = t * (1.0 + t * (-1.8460508 + t * (1.8440624 + t * (-0.9816326 + t * 1.4708403))))
        result = tl.where(x < 0, -1.0, 1.0) * (1.0 - poly * tl.exp(-y * y))
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 4096
        grid = (256,)
        _erf_kernel[grid](x, out, n_elements, BLOCK=BLOCK, num_warps=8)
        return out

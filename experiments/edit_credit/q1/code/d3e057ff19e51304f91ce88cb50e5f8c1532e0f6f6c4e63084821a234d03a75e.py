import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_avgpool1d_kernel(x_ptr, out_ptr, T, BLOCK: tl.constexpr):
    # x: (B, C, T) -> triu then AdaptiveAvgPool1d(1) -> (B, C, 1)
    # out[b, c] = (1/T) * sum_{t >= c} x[b, c, t]
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * tl.num_programs(1) + c) * T
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, T - c, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < (T - c)
        vals = tl.load(x_ptr + base + c + offs, mask=mask, other=0.0)
        total += tl.sum(vals)
    out = total / T
    tl.store(out_ptr + b * tl.num_programs(1) + c, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, T = x.shape
        out = torch.empty((B, C, 1), dtype=x.dtype, device=x.device)
        grid = (B, C)
        _triu_avgpool1d_kernel[grid](x, out, T, BLOCK=256)
        return out

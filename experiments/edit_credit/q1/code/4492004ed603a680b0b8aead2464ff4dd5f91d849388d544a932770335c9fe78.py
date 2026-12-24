import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK)
    for off in range(pid * BLOCK, total, num_progs):
        idx = off * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        xv = tl.load(x_ptr + idx, mask=mask)
        xv = tl.minimum(tl.maximum(xv, 0.0), 6.0)
        yv = tl.load(y_ptr + idx, mask=mask)
        result = tl.minimum(xv, 6.0)
        result = tl.where((xv > 0) & (yv > 0), 1.0, 0.0)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu6_logical_and_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out

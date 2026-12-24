import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # relu then relu6: max(0, x) then clamp to [0, 6]
        y = tl.maximum(x, 0.0)
        y = tl.minimum(y, 6.0)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu6_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

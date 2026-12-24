import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_relu6_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprogs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # relu then relu6: clamp to [0, 6]
        y = tl.minimum(tl.maximum(x, 0.0), 6.0)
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
        _relu_relu6_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

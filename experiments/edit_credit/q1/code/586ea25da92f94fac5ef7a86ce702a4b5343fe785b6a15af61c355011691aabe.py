import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_leaky_relu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = pid * BLOCK
    for _ in range(0, 1):
        for i in range(offs, offs + BLOCK, BLOCK):
            idx = i
            mask = idx < n_elements
            x = tl.load(x_ptr + idx, mask=mask)
            y = tl.maximum(x, 0.0)
            y = tl.where(y > 0, y, 0.01 * y)
            tl.store(out_ptr + idx, y, mask=mask)
        offs += num_progs * BLOCK


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _relu_leaky_relu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

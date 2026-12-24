import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_scalar_kernel(x_ptr, out_ptr, n_elements, floor_input, scalar, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    stride = num_progs * BLOCK
    for start in range(pid * BLOCK, n_elements, stride):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.floor(x + floor_input)
        y = scalar * y
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, floor_input, scalar_tensor_input):
        super().__init__()
        self.floor_input = floor_input
        self.scalar_tensor_input = scalar_tensor_input

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _floor_scalar_kernel[grid](
            x, out, n_elements,
            self.floor_input, self.scalar_tensor_input,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out

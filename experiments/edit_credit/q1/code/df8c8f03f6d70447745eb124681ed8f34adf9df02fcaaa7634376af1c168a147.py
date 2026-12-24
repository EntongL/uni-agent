import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_maximum_kernel(x1_ptr, x2_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(x1_ptr + offs, mask=mask)
        b = tl.load(x2_ptr + offs, mask=mask)
        result = tl.maximum(tl.log(a + 1), b)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input1_shape, input2_shape):
        super().__init__()
        self.input1_shape = input1_shape
        self.input2_shape = input2_shape

    def forward(self, x1, x2):
        out = torch.empty_like(x1)
        n_elements = x1.numel()
        BLOCK = 1024
        grid = (256,)
        _log1p_maximum_kernel[grid](x1, x2, out, n_elements, BLOCK=BLOCK)
        return out

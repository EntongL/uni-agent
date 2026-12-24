import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        mask = offset < n_elements
        idx = offset + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + idx, mask=mask)
        x = tl.maximum(x, 0.0)
        result = (x == float("inf")) | (x == float("-inf"))
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x, dtype=torch.bool)
        BLOCK = 1024
        grid = (256,)
        _relu_isinf_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out

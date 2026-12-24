import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK_SIZE, n_elements, num_progs * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.maximum(x, 0.0)
        result = (y == float("inf")).to(tl.int8)
        tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _relu_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

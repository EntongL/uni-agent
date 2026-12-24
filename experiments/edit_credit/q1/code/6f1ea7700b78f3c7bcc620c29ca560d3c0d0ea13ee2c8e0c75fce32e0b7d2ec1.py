import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_sub_kernel(x_ptr, y_ptr, inf_out_ptr, diff_out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    inf_check = (x == float("inf")) | (x == float("-inf"))
    diff = x - y
    tl.store(inf_out_ptr + offsets, inf_check, mask=mask)
    tl.store(diff_out_ptr + offsets, diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape_x):
        super().__init__()
        self.y = nn.Parameter(torch.randn(*shape_x))

    def forward(self, x):
        x = x.contiguous()
        y = self.y.contiguous()
        n_elements = x.numel()
        inf_check = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        diff = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_sub_kernel[grid](x, y, inf_check, diff, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return inf_check, diff

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_sub_kernel(x_ptr, y_ptr, inf_out_ptr, diff_out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    inf_check = (x == float('inf')) | (x == float('-inf'))
    diff = x - y
    tl.store(inf_out_ptr + offs, inf_check, mask=mask)
    tl.store(diff_out_ptr + offs, diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape_x):
        super().__init__()
        self.y = nn.Parameter(torch.randn(*shape_x))

    def forward(self, x):
        inf_check = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        diff = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _isinf_sub_kernel[grid](x, self.y, inf_check, diff, n_elements, BLOCK=BLOCK)
        return inf_check, diff

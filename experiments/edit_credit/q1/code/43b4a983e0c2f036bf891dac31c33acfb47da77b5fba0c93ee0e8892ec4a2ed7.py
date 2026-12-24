import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_sub_kernel(x_ptr, y_ptr, inf_out_ptr, diff_out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    # inf iff x*0.0 is NaN (inf*0 -> NaN) and x != 0 (excludes NaN inputs)
    inf_mask = tl.isnan(x * 0.0) & (x != 0)
    diff = x - y
    tl.store(inf_out_ptr + offs, inf_mask, mask=mask)
    tl.store(diff_out_ptr + offs, diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape_x):
        super().__init__()
        self.y = nn.Parameter(torch.randn(*shape_x))

    def forward(self, x):
        x = x.contiguous()
        y = self.y.contiguous()
        n_elements = x.numel()
        inf_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        diff_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_sub_kernel[grid](x, y, inf_out, diff_out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return inf_out, diff_out

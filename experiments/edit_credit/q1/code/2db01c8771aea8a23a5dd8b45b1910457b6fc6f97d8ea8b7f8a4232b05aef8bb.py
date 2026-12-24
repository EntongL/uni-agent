import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_sub_kernel(X, Y, INF_OUT, DIFF_OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    inf_check = (x == float("inf")) | (x == float("-inf"))
    diff = x - y
    tl.store(INF_OUT + offsets, inf_check, mask=mask)
    tl.store(DIFF_OUT + offsets, diff, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape_x):
        super().__init__()
        self.y = nn.Parameter(torch.randn(*shape_x))

    def forward(self, x):
        x = x.contiguous()
        y = self.y.contiguous()
        shape = x.shape
        n_elements = x.numel()
        inf_check = torch.empty(shape, device=x.device, dtype=torch.bool)
        diff = torch.empty(shape, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isinf_sub_kernel[grid](x, y, inf_check, diff, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return inf_check, diff

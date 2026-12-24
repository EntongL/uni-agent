import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_sigmoid_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    # isneginf: element equals negative infinity
    neg_inf_mask = (x == float('-inf'))
    # bool cast to float: True -> 1.0, False -> 0.0, then sigmoid
    sel = tl.where(neg_inf_mask, 1.0, 0.0)
    # sigmoid(sel) = 1 / (1 + exp(-sel))
    y = tl.sigmoid(sel)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x, dtype=torch.float32)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        # number of programs to cover total_elements
        num_programs = triton.cdiv(total_elements, BLOCK_SIZE)
        _isneginf_sigmoid_kernel[(num_programs,)](x, y, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def isneginf_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask)
    result = tl.full([BLOCK_SIZE], False, dtype=tl.int8)
    tl.store(out_ptr + offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        # The reference loop applies isneginf twice:
        # iter 1: x = isneginf(original) -> bool tensor
        # iter 2: x = isneginf(bool) -> all False (bools can't be -inf)
        # So the result is always an all-False boolean tensor of same shape.
        result = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        isneginf_kernel[grid](x, result, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return result

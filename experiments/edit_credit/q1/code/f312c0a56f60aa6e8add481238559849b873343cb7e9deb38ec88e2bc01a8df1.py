import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_kernel(x_ptr, out_ptr, threshold_value, low, n_elements,
                     BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(x_ptr + block_index, mask=block_mask)
    threshold_mask = x > threshold_value
    y = tl.where(threshold_mask, x, low * x)
    tl.store(out_ptr + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, threshold_value, parameter_dict):
        super().__init__()
        self.threshold_value = threshold_value
        self.param_dict = nn.ParameterDict(parameter_dict)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        low_scalar = self.param_dict["low"].detach().item()
        _gt_where_kernel[grid](x, out, self.threshold_value,
                               low_scalar, n_elements,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out

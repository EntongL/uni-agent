import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_add_param_kernel(x_ptr, param_ptr, out_ptr, n_elements, param_n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # sigmoid: 1 / (1 + exp(-x))
    sig = 1.0 / (1.0 + tl.exp(-x))
    # param broadcasts: if param_n == 1, load param[0]; else load param[offsets]
    p_offsets = tl.where(param_n == 1, 0, offsets)
    p_mask = mask & (p_offsets < param_n)
    p = tl.load(param_ptr + p_offsets, mask=p_mask, other=0.0)
    result = sig + p
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        self.param = nn.Parameter(torch.randn(parameter_size))

    def forward(self, x):
        x = x.contiguous()
        param = self.param.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        param_n = param.numel()
        BLOCK_SIZE = triton.next_power_of_2(max(1, n_elements))
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_add_param_kernel[grid](x, param, out, n_elements, param_n, BLOCK_SIZE=BLOCK_SIZE)
        return out

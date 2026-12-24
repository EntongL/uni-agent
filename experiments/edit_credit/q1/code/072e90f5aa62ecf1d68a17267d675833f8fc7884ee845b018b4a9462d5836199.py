import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # x is bool; logical_not then softplus on float
    not_x = tl.logical_not(x).to(tl.float32)
    # softplus: log(1 + exp(x))
    result = tl.log(1.0 + tl.exp(not_x))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_not_softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

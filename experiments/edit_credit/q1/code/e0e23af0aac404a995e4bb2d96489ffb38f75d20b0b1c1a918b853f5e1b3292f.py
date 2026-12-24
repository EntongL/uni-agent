import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # One program handles one BLOCK_SIZE tile of the flattened tensor.
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    r = tl.maximum(x, 0.0)                    # torch.relu(x)
    res = tl.where(r > 0.5, r, r * 2.0)       # torch.where(r > 0.5, r, r * 2)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 512
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu_where_kernel[grid](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

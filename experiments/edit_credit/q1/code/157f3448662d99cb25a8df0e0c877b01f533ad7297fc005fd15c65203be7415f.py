import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_ceil_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # reference: torch.neg(x) then torch.ceil(x)  ==  ceil(-x)
    y = tl.ceil(-x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        x = x.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_ceil_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.tensor([0.5, -1.5, 2.3], dtype=torch.float)
    return [x]


def get_init_inputs():
    return []

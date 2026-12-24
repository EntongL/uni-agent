import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask)
    # -inf has the all-ones pattern in the IEEE-754 bit representation.
    neg_inf = -float('inf')
    res = (x == neg_inf).to(tl.int8)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _isneginf_kernel[grid](x, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out

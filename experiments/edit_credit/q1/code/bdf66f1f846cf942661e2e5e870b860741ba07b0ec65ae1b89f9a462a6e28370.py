import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # isneginf: True only where x is negative infinity (-inf)
    res = x == float("-inf")
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1)
        n_elements = x2d.numel()
        y = torch.empty(x2d.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isneginf_kernel[grid](x2d, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y.reshape(orig_shape)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    res = (x == float("-inf")) & (x == float("-inf"))
    tl.store(OUT + offs, res, mask=mask)


def _launch_isneginf(x, out):
    x2d = x.reshape(-1)
    n = x2d.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _isneginf_kernel[grid](x2d, out.reshape(-1), n, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        _launch_isneginf(x, out)
        return out

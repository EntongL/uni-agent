import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log_prelu_kernel(X, W, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    x = tl.load(X + offs, mask=mask)
    lx = tl.log(x)
    w = tl.load(W)
    res = tl.where(lx > 0, lx, w * lx)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)
        self._num_parameters = num_parameters

    def forward(self, x):
        x_shape = x.shape
        total_elems = x.numel()
        x_flat = x.contiguous().view(-1)
        out = torch.empty_like(x_flat)
        weight = self.prelu.weight

        # Choose a block size; single weight element so load scalar.
        BLOCK_SIZE = 1024
        # Number of programs to cover total_elems
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _log_prelu_kernel[grid](x_flat, weight, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x_shape)

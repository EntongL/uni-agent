import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _log_prelu_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    w = tl.load(W)
    lx = tl.log(x)
    pos = tl.maximum(lx, 0.0)
    neg = w * tl.minimum(lx, 0.0)
    res = pos + neg
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        x_flat = x.contiguous()
        out_flat = out.view(-1)
        x_flat_view = x_flat.view(-1)
        n_elements = x_flat_view.numel()
        BLOCK_SIZE = 1024
        # number of programs needed to cover n_elements
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        _log_prelu_kernel[(nprog,)](x_flat_view, self.prelu.weight, out_flat,
                                    n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)

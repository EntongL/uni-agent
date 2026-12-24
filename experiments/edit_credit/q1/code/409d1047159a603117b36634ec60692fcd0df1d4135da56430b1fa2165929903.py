import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_prelu_kernel(X, W, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W)
    y = tl.log(x, mask=mask)
    # PReLU: out = y if y > 0 else w * y
    res = tl.where(y > 0, y, w * y)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        w = self.prelu.weight
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_prelu_kernel[grid](x, w, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

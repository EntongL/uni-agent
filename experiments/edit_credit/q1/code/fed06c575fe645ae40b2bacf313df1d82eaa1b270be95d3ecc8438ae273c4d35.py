import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_prelu_kernel(X, W, OUT, N_ELEMENTS, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_ELEMENTS

    x = tl.load(X + offsets, mask=mask)
    w_val = tl.load(W)

    # log then PReLU: y = log(x) if log(x) > 0 else w * log(x)
    lx = tl.log(x)
    result = tl.where(lx > 0, lx, w_val * lx)

    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _log_prelu_kernel[grid](x, self.prelu.weight, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

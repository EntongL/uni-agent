import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_prelu_kernel(Xp, Ap, Op, N_TOTAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_TOTAL
    x = tl.load(Xp + offs, mask=mask)
    lx = tl.log(x)
    a = tl.load(Ap)  # scalar alpha broadcast
    # PReLU: relu(lx) + a * min(0, lx) = where(lx > 0, lx, a*lx)
    res = tl.where(lx > 0, lx, a * lx)
    tl.store(Op + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        N_TOTAL = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N_TOTAL, BLOCK_SIZE),)
        _log_prelu_kernel[grid](x, self.prelu.weight, out, N_TOTAL, BLOCK_SIZE=BLOCK_SIZE)
        return out

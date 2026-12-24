import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_softplus_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # x is bool; logical_not -> not x
    neg = tl.where(x != 0, 0, 1)
    xf = neg.to(tl.float32)
    # softplus: log(1 + exp(xf))
    res = tl.log(1.0 + tl.exp(xf))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        numel = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        BLOCK = 4096
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _logical_not_softplus_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out

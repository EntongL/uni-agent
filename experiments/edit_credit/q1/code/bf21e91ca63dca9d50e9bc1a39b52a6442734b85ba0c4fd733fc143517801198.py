import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_sigmoid_kernel(X, Y, N_TOTAL, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_TOTAL
    xv = tl.load(X + offs, mask=mask)
    # isneginf: strictly negative infinity
    neg_inf = -float("inf")
    isneg = (xv == neg_inf)
    # bool -> float32 cast (False=0.0, True=1.0) then sigmoid
    bval = isneg.to(tl.float32)
    sig = tl.sigmoid(bval)
    tl.store(Y + offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _isneginf_sigmoid_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out

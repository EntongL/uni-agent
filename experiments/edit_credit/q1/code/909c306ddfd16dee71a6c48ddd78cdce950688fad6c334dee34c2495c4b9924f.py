import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(P, T, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    p = tl.load(P + offs, mask=mask, other=0.0)
    t = tl.load(T + offs, mask=mask, other=0.0)
    r = p * t
    tl.store(OUT + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        total_elems = predictions.numel()
        out = torch.empty_like(predictions)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _probe_kernel[grid](predictions, targets, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out

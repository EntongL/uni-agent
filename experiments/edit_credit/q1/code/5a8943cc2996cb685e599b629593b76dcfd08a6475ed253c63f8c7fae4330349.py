import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_logical_not_kernel(P, T, OUT, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    p = tl.load(P + offs, mask=mask, other=0.0)
    t = tl.load(T + offs, mask=mask, other=0.0)
    d = p - t
    tl.store(OUT + pid, tl.sum(d * d, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        numel = predictions.numel()
        BLOCK_SIZE = 1024
        grid = 256
        device = predictions.device
        out = torch.empty(grid, device=device, dtype=torch.float32)
        _mse_logical_not_kernel[(grid,)](predictions, targets, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out

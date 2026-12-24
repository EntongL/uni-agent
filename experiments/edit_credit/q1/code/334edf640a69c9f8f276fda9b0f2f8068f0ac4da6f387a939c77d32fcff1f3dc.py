import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_logical_not_kernel(P, T, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    p = tl.load(P + offs)
    t = tl.load(T + offs)
    d = p - t
    sq = d * d
    tl.store(OUT + offs, sq)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        total_elems = predictions.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        sq = torch.empty_like(predictions)
        _mse_loss_logical_not_kernel[grid](predictions, targets, sq, BLOCK_SIZE=BLOCK_SIZE)
        loss = sq.mean()
        logical_not_loss = torch.logical_not(loss)
        return logical_not_loss

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_logical_not_kernel(P, T, OUT, total_elems, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems
    p = tl.load(P + offs, mask=mask, other=0.0)
    t = tl.load(T + offs, mask=mask, other=0.0)
    d = p - t
    sq = d * d
    total = tl.sum(tl.where(mask, sq, 0.0), axis=0)
    loss = total / total_elems
    logical_not_loss = tl.where(loss == 0.0, 1.0, 0.0)
    tl.store(OUT + offs, tl.full((BLOCK_SIZE,), logical_not_loss, dtype=tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        total_elems = predictions.numel()
        out = torch.empty((1,), device=predictions.device, dtype=torch.float32)
        BLOCK_SIZE = triton.next_power_of_2(total_elems)
        _mse_loss_logical_not_kernel[(1,)](predictions, targets, out, total_elems, BLOCK_SIZE=BLOCK_SIZE)
        return out

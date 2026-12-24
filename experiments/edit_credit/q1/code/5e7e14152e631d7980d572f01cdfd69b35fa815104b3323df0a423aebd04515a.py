import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(pred_ptr, tgt_ptr, part_ptr, n_elements, n_inv, BLOCK_SIZE: tl.constexpr):
    # one program handles one tile of BLOCK_SIZE elements
    # stores partial_sum = sum((p - t)^2) for the elements in this tile
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    p = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    diff = p - t
    sq = diff * diff
    sq = tl.where(mask, sq, 0.0)
    tl.store(part_ptr + pid, tl.sum(sq))


@triton.jit
def _reduce_kernel(part_ptr, out_ptr, n_tiles, n_elements, n_inv, BLOCK_SIZE: tl.constexpr):
    # reduce partials: loss = (1/n) * sum(partials)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_tiles
    vals = tl.load(part_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    vals = tl.where(mask, vals, 0.0)
    total = tl.sum(vals)
    loss = total * n_inv
    # torch.logical_not(loss) for a float scalar tensor: True iff loss == 0.0
    is_zero = (loss == 0.0)
    tl.store(out_ptr, is_zero.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        n = predictions.numel()
        device = predictions.device
        n_inv = 1.0 / float(n)

        BLOCK_SIZE = 1024
        n_tiles = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        part = torch.empty(n_tiles, device=device, dtype=torch.float32)
        out = torch.empty((), device=device, dtype=torch.bool)

        _partial_kernel[(n_tiles,)](predictions, targets, part, n, n_inv, BLOCK_SIZE=BLOCK_SIZE)

        RB = 1024
        n_rb = (n_tiles + RB - 1) // RB
        _reduce_kernel[(n_rb,)](part, out, n_tiles, n, n_inv, BLOCK_SIZE=RB)
        return out

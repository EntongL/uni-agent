import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_not_kernel(pred_ptr, tgt_ptr, part_ptr, out_ptr,
                    n_elements, n_inv,
                    GRID: tl.constexpr, CHUNK: tl.constexpr, TILE: tl.constexpr):
    # Single fused kernel (one launch).
    #
    # The tensor of n_elements floats is split into GRID contiguous, equally-sized
    # chunks of CHUNK elements.  Program `pid` walks its chunk in TILE-sized tiles
    # and accumulates the per-chunk sum of squared error (in ascending element
    # order, so the running partial order is deterministic).  Program 0 then folds
    # the GRID per-chunk partials in ascending tile order into
    #     loss = (1 / n) * sum(sum_k)
    # which is the exact mean-squared-error scalar, and stores
    # logical_not(loss)  ==  (loss == 0.0).
    pid = tl.program_id(0)

    if pid == 0:
        base = 0
    else:
        base = pid * CHUNK

    acc = 0.0
    end = base + CHUNK
    for start in range(base, end, TILE):
        offs = start + tl.arange(0, TILE)
        mask = offs < end
        p = tl.load(pred_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        diff = p - t
        sq = tl.where(mask, diff * diff, 0.0)
        acc += tl.sum(sq)
    tl.store(part_ptr + pid, acc)

    if pid == 0:
        # fold the GRID per-chunk partials in ascending tile order
        total = 0.0
        for k in range(GRID):
            total += tl.load(part_ptr + k)
        loss = total * n_inv
        is_zero = (loss == 0.0)
        tl.store(out_ptr, is_zero.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        n = predictions.numel()
        device = predictions.device
        n_inv = 1.0 / float(n)

        GRID = 256
        out = torch.empty((), device=device, dtype=torch.bool)
        part = torch.empty(GRID, device=device, dtype=torch.float32)

        # contiguous, equally-sized chunks; TILE must divide CHUNK
        CHUNK = (n + GRID - 1) // GRID
        TILE = max(1, CHUNK // 8)
        _mse_not_kernel[(GRID,)](
            predictions, targets, part, out, n, n_inv,
            GRID=GRID, CHUNK=CHUNK, TILE=TILE,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_partial_kernel(
    x_ptr,
    target_ptr,
    isin_ptr,
    partial_ptr,
    rows,
    cols,
    target_numel,
    nprog,
    BLOCK: tl.constexpr,
):
    # 2D problem: x is (rows, cols), target is (cols,) broadcast per row.
    # Each program handles a contiguous block of columns on a single row and
    # writes its per-element isin flags plus its partial sum of squared diffs.
    pid = tl.program_id(0)

    total_blocks = rows * ((cols + BLOCK - 1) // BLOCK)

    acc = 0.0
    for blk in range(pid, total_blocks, nprog):
        row = blk // ((cols + BLOCK - 1) // BLOCK)
        cblk = blk % ((cols + BLOCK - 1) // BLOCK)
        offs = cblk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < cols
        base = row * cols
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)

        hit = tl.zeros([BLOCK], dtype=tl.int1)
        ssq = tl.zeros([BLOCK], dtype=tl.float32)
        for t in range(0, target_numel):
            tv = tl.load(target_ptr + t)
            hit = hit | (x == tv)
            d = x - tv
            ssq = ssq + d * d
        hit = tl.where(mask, hit, False)
        tl.store(isin_ptr + base + offs, hit.to(tl.int8), mask=mask)

        acc += tl.sum(tl.where(mask, ssq, 0.0))

    tl.store(partial_ptr + pid, acc)


@triton.jit
def _reduce_kernel(partial_ptr, loss_ptr, nprog, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nprog
    vals = tl.load(partial_ptr + offs, mask=mask, other=0.0)
    tl.store(loss_ptr, tl.sum(vals))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        rows, cols = x.shape
        target_numel = target.numel()

        is_in = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        loss = torch.empty((), dtype=x.dtype, device=x.device)
        partial = torch.empty(256, dtype=x.dtype, device=x.device)

        BLOCK = 256
        grid = (256,)
        _isin_partial_kernel[grid](
            x,
            target,
            is_in,
            partial,
            rows,
            cols,
            target_numel,
            256,
            BLOCK=BLOCK,
        )
        _reduce_kernel[(1,)](partial, loss, 256, BLOCK=256)

        # partials hold sum of squared diffs; divide by numel for the mean
        loss = loss / (rows * cols)
        return is_in, loss

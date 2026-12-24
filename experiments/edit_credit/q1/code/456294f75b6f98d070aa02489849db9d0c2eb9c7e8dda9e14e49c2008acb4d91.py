import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    isin_ptr,
    loss_ptr,
    rows,
    cols,
    target_numel,
    BLOCK: tl.constexpr,
):
    # 2D problem: x is (rows, cols), target is (cols,) broadcast per row.
    # Each program handles a contiguous block of columns on a single row.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    total_blocks = rows * ((cols + BLOCK - 1) // BLOCK)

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

        tl.atomic_add(loss_ptr, tl.sum(tl.where(mask, ssq, 0.0)))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        rows, cols = x.shape
        target_numel = target.numel()

        is_in = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        loss = torch.zeros((), dtype=x.dtype, device=x.device)

        BLOCK = 256
        grid = (256,)
        _isin_mse_kernel[grid](
            x,
            target,
            is_in,
            loss,
            rows,
            cols,
            target_numel,
            BLOCK=BLOCK,
        )

        # kernel atomically accumulates sum of squared diffs; divide by numel
        loss = loss / (rows * cols)
        return is_in, loss

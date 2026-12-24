import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    isin_ptr,
    ssd_ptr,
    rows,
    cols,
    target_numel,
    BLOCK: tl.constexpr,
):
    # 2D problem: x is (rows, cols), target is (cols,) broadcast per row.
    # Each program handles one tile of the flattened (rows, cols) x tensor and
    # writes the per-element isin flag plus the per-element squared diff.
    pid = tl.program_id(0)
    total = rows * cols
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    hit = tl.zeros([BLOCK], dtype=tl.int1)
    ssd = tl.zeros([BLOCK], dtype=tl.float32)
    for t in range(0, target_numel):
        tv = tl.load(target_ptr + t)
        hit = hit | (x == tv)
        d = x - tv
        ssd = ssd + d * d

    hit = tl.where(mask, hit, False)
    ssd = tl.where(mask, ssd, 0.0)
    tl.store(isin_ptr + offs, hit.to(tl.int8), mask=mask)
    tl.store(ssd_ptr + offs, ssd, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        rows, cols = x.shape
        numel = rows * cols
        target_numel = target.numel()

        is_in = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        ssd = torch.empty(x.shape, dtype=x.dtype, device=x.device)

        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _isin_mse_kernel[grid](
            x,
            target,
            is_in,
            ssd,
            rows,
            cols,
            target_numel,
            BLOCK=BLOCK,
        )

        # Return the scalar mean squared error loss as a plain 0-dim tensor.
        return (ssd.sum() / numel)

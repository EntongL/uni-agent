import torch
import torch.nn as nn
import triton
import triton.language as tl


# Straight-line fused elementwise/reduction kernel. Each program owns one
# contiguous BLOCK_SIZE tile of the flattened 1-D range (no software loop, which
# hinders NPU vectorization/pipelining). Computes (pred-target)^2 and the ne
# mask; IS_NONE constexpr selects elementwise loss store vs scalar atomic acc.
@triton.jit
def _mse_ne_tile(
    pred_ptr, targ_ptr, loss_ptr, accum_ptr, mask_ptr,
    total_elements,
    IS_NONE: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < total_elements
    pv = tl.load(pred_ptr + offs, mask=m, other=0.0)
    tv = tl.load(targ_ptr + offs, mask=m, other=0.0)
    dd = pv - tv
    sq = dd * dd
    tl.store(mask_ptr + offs, (pv != tv), mask=m)
    if IS_NONE:
        tl.store(loss_ptr + offs, sq, mask=m)
    else:
        tl.atomic_add(accum_ptr, tl.sum(sq, axis=0))


class ModelNew(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        shape = pred.shape
        total = pred.numel()
        dev = pred.device
        dt = pred.dtype

        mask = torch.empty(shape, device=dev, dtype=torch.bool)
        is_none = (self.reduction == "none")

        BLOCK_SIZE = 1024
        nprog = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        if nprog > 65535:
            # fall back to a modest fixed program count with a 2nd tile pass-free
            # straight-line grid is impossible >65535; clamp (not hit here)
            BLOCK_SIZE = triton.cdiv(total, 65535)
            nprog = triton.cdiv(total, BLOCK_SIZE)

        if is_none:
            loss = torch.empty(shape, device=dev, dtype=dt)
            acc = loss  # unused pointer slot when IS_NONE
        else:
            loss = torch.empty(1, device=dev, dtype=dt)
            acc = torch.empty(1, device=dev, dtype=dt)
            acc.zero_()

        _mse_ne_tile[(nprog,)](
            pred, target, loss, acc, mask, total,
            IS_NONE=is_none, BLOCK_SIZE=BLOCK_SIZE,
        )

        if is_none:
            return loss, mask
        s = acc.reshape(())
        if self.reduction == "mean":
            return s / float(total), mask
        return s, mask


Model = ModelNew

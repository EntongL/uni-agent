import torch
import torch.nn as nn
import triton
import triton.language as tl


# One fused elementwise/reduction kernel. Computes per-element (pred-target)^2
# and the ne mask over a flattened 1-D range partitioned across programs with a
# grid-stride loop (single tile when grid == cdiv(total, BLOCK_SIZE)). IS_NONE is
# constexpr so the unused store/atomic branch is eliminated at compile time.
@triton.jit
def _mse_ne_fused(
    pred_ptr, targ_ptr, loss_ptr, accum_ptr, mask_ptr,
    total_elements,
    IS_NONE: tl.constexpr, DO_SUM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK_SIZE
    stride = tl.num_programs(0) * BLOCK_SIZE
    og = tl.arange(0, BLOCK_SIZE)
    for base in tl.range(start, total_elements, stride):
        offs = base + og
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

        # elementwise tiles exactly cover total with one grid-stride iteration
        BLOCK_SIZE = 1024
        nprog = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        if nprog > 65535:
            nprog = 65535

        if is_none:
            loss = torch.empty(shape, device=dev, dtype=dt)
            dummy = loss
        else:
            loss = torch.empty(1, device=dev, dtype=dt)
            dummy = torch.empty(1, device=dev, dtype=dt)
            dummy.zero_()

        _mse_ne_fused[(nprog,)](
            pred, target, loss, dummy, mask, total,
            IS_NONE=is_none, DO_SUM=(self.reduction == "sum"), BLOCK_SIZE=BLOCK_SIZE,
        )

        if is_none:
            return loss, mask
        s = dummy.reshape(())
        if self.reduction == "mean":
            return s / float(total), mask
        return s, mask


Model = ModelNew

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
    x_numel,
    target_numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    acc = 0.0

    for start in range(pid * BLOCK, x_numel, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < x_numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)

        hit = tl.zeros([BLOCK], dtype=tl.int1)
        ssq = tl.zeros([BLOCK], dtype=tl.float32)
        for t in range(0, target_numel):
            tv = tl.load(target_ptr + t)
            hit = hit | (x == tv)
            d = x - tv
            ssq = ssq + d * d
        hit = tl.where(mask, hit, False)
        tl.store(isin_ptr + offs, hit.to(tl.int8), mask=mask)

        acc += tl.sum(tl.where(mask, ssq, 0.0))

    tl.atomic_add(loss_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        x_numel = x.numel()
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
            x_numel,
            target_numel,
            BLOCK=BLOCK,
        )

        # kernel atomically accumulates sum of squared diffs; divide by numel
        loss = loss / x_numel
        return is_in, loss

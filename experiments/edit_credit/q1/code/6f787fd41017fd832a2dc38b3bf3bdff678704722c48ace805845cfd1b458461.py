import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(
    x_ptr,
    target_ptr,
    out_ptr,
    total,
    target_len,
    BLOCK: tl.constexpr,
):
    # For each element of x (flattened), check whether its value equals any
    # element of target (flattened). Exact equality, matching torch.isin.
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        xv = tl.load(x_ptr + n, mask=mask, other=0.0)
        found = tl.zeros((BLOCK,), dtype=tl.int1)
        for t in range(0, target_len):
            tv = tl.load(target_ptr + t)
            found = found | (xv == tv)
        tl.store(out_ptr + n, found, mask=mask)


@triton.jit
def _mse_kernel(
    x_ptr,
    target_ptr,
    out_ptr,
    total,
    target_len,
    BLOCK: tl.constexpr,
):
    # Mean squared error: sum((x - target)^2) / total, where target is the
    # last-dimension broadcast against x (matching F.mse_loss default "mean").
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        xv = tl.load(x_ptr + n, mask=mask, other=0.0)
        # target broadcasts along the last dim (target_len elements).
        tcol = n % target_len
        tv = tl.load(target_ptr + tcol, mask=mask, other=0.0)
        diff = xv - tv
        sq = diff * diff
        acc = tl.sum(tl.where(mask, sq, 0.0), axis=0)
        tl.atomic_add(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, target: torch.Tensor):
        x_flat = x.reshape(-1)
        target_flat = target.reshape(-1)
        total = x_flat.numel()
        target_len = target_flat.numel()

        is_in = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK = 1024
        grid = (256,)
        _isin_kernel[grid](
            x_flat, target_flat, is_in, total, target_len, BLOCK=BLOCK,
        )

        loss = torch.zeros((), dtype=x.dtype, device=x.device)
        _mse_kernel[grid](
            x_flat, target_flat, loss, total, target_len, BLOCK=BLOCK,
        )
        loss = loss / total

        return is_in, loss

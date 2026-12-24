import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    is_in_ptr,
    loss_ptr,
    total,
    target_len,
    BLOCK: tl.constexpr,
):
    # Single fused kernel: for each element of x (flattened) compute
    #   - is_in[i] = whether x[i] equals any element of target (torch.isin)
    #   - accumulate (x[i] - target[i % target_len])^2 into loss_ptr
    # target broadcasts along the last dim, matching F.mse_loss default "mean".
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        xv = tl.load(x_ptr + n, mask=mask, other=0.0)

        # isin: exact equality against every element of target
        found = tl.zeros((BLOCK,), dtype=tl.int1)
        for t in range(0, target_len):
            tv = tl.load(target_ptr + t)
            found = found | (xv == tv)
        tl.store(is_in_ptr + n, found, mask=mask)

        # mse: target broadcasts along the last dim
        tcol = n % target_len
        tv2 = tl.load(target_ptr + tcol, mask=mask, other=0.0)
        diff = xv - tv2
        sq = diff * diff
        acc = tl.sum(tl.where(mask, sq, 0.0), axis=0)
        tl.atomic_add(loss_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, target: torch.Tensor):
        x_flat = x.reshape(-1)
        target_flat = target.reshape(-1)
        total = x_flat.numel()
        target_len = target_flat.numel()

        is_in = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        loss = torch.zeros((), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        grid = (256,)
        _isin_mse_kernel[grid](
            x_flat, target_flat, is_in, loss, total, target_len, BLOCK=BLOCK,
        )
        loss = loss / total

        return is_in, loss

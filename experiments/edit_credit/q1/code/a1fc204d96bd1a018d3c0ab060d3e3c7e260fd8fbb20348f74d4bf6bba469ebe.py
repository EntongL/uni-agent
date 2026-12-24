import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_mse_kernel(
    x_ptr,
    target_ptr,
    isin_ptr,
    mse_sum_ptr,
    x_numel,
    target_numel,
    BLOCK_X: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Single fused kernel: per x-element, compute membership in target (isin)
    # and accumulate the squared difference (for mse). Fixed grid of programs,
    # each loops over tiles of x with tl.num_programs.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    acc = tl.zeros((BLOCK_X,), dtype=tl.float32)
    for start in range(pid * BLOCK_X, x_numel, npg * BLOCK_X):
        x_offs = start + tl.arange(0, BLOCK_X)
        x_mask = x_offs < x_numel
        x_vals = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)
        x_vals_f = x_vals.to(tl.float32)

        # isin: membership test against the small target set
        found = tl.zeros((BLOCK_X,), dtype=tl.int1)
        for t_start in range(0, target_numel, BLOCK_T):
            t_offs = t_start + tl.arange(0, BLOCK_T)
            t_mask = t_offs < target_numel
            t_vals = tl.load(target_ptr + t_offs, mask=t_mask, other=0.0)
            cmp = x_vals[:, None] == t_vals[None, :]
            cmp = tl.where(t_mask[None, :], cmp, False)
            row_hit = tl.max(cmp.to(tl.int32), axis=1) > 0
            found = found | row_hit
        tl.store(isin_ptr + x_offs, found.to(tl.int8), mask=x_mask)

        # mse: squared difference vs broadcast target (target is 1-D)
        t_offs = x_offs % target_numel
        t_vals = tl.load(target_ptr + t_offs, mask=x_mask, other=0.0).to(tl.float32)
        diff = x_vals_f - t_vals
        acc += diff * diff

    total = tl.sum(acc, axis=0)
    tl.atomic_add(mse_sum_ptr, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        device = x.device
        x_flat = x.reshape(-1)
        target_flat = target.reshape(-1)
        x_numel = x_flat.numel()
        target_numel = target_flat.numel()

        is_in = torch.empty(x.shape, dtype=torch.bool, device=device)
        loss = torch.zeros((), dtype=x.dtype, device=device)

        if x_numel > 0:
            buf = torch.zeros(1, dtype=torch.float32, device=device)
            BLOCK_X = 64
            BLOCK_T = 16
            _isin_mse_kernel[(256,)](
                x_flat,
                target_flat,
                is_in,
                buf,
                x_numel,
                target_numel,
                BLOCK_X=BLOCK_X,
                BLOCK_T=BLOCK_T,
            )
            loss = (buf[0] / float(x_numel)).to(x.dtype)

        return is_in, loss

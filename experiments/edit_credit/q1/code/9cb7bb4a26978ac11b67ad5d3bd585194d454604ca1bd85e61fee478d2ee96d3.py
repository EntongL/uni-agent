import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(
    x_ptr,
    target_ptr,
    out_ptr,
    x_numel,
    target_numel,
    BLOCK_X: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Fixed grid of programs; each loops over tiles of x with tl.num_programs.
    # For each x element, test membership in the (small) target set.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK_X, x_numel, npg * BLOCK_X):
        x_offs = start + tl.arange(0, BLOCK_X)
        x_mask = x_offs < x_numel
        x_vals = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)

        found = tl.zeros((BLOCK_X,), dtype=tl.int1)
        for t_start in range(0, target_numel, BLOCK_T):
            t_offs = t_start + tl.arange(0, BLOCK_T)
            t_mask = t_offs < target_numel
            t_vals = tl.load(target_ptr + t_offs, mask=t_mask, other=0.0)
            # broadcast compare: (BLOCK_X, 1) vs (1, BLOCK_T)
            cmp = x_vals[:, None] == t_vals[None, :]
            cmp = tl.where(t_mask[None, :], cmp, False)
            row_hit = tl.max(cmp.to(tl.int32), axis=1) > 0
            found = found | row_hit

        tl.store(out_ptr + x_offs, found.to(tl.int8), mask=x_mask)


@triton.jit
def _mse_kernel(
    x_ptr,
    target_ptr,
    out_ptr,
    x_numel,
    target_numel,
    BLOCK: tl.constexpr,
):
    # Compute sum of squared differences, then mean over numel.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(pid * BLOCK, x_numel, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < x_numel
        x_vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # target is broadcast along x (1-D of length target_numel)
        t_offs = offs % target_numel
        t_vals = tl.load(target_ptr + t_offs, mask=mask, other=0.0).to(tl.float32)
        diff = x_vals - t_vals
        acc += diff * diff
    total = tl.sum(acc, axis=0)
    tl.atomic_add(out_ptr, total)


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

        if x_numel > 0:
            BLOCK_X = 256
            BLOCK_T = 64
            _isin_kernel[(256,)](
                x_flat,
                target_flat,
                is_in,
                x_numel,
                target_numel,
                BLOCK_X=BLOCK_X,
                BLOCK_T=BLOCK_T,
            )

        # MSE loss: scalar, mean reduction
        loss = torch.zeros((), dtype=x.dtype, device=device)
        if x_numel > 0:
            # accumulate into a float32 buffer, then convert
            buf = torch.zeros(1, dtype=torch.float32, device=device)
            BLOCK = 1024
            _mse_kernel[(256,)](
                x_flat,
                target_flat,
                buf,
                x_numel,
                target_numel,
                BLOCK=BLOCK,
            )
            loss = (buf[0] / float(x_numel)).to(x.dtype)

        return is_in, loss

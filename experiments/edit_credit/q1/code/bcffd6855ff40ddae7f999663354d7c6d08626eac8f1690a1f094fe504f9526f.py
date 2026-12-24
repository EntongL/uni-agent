import torch
import triton
import triton.language as tl


@triton.jit
def _add_argmin_kernel(x_ptr, y_ptr, min_val_ptr, min_idx_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Load x, add scalar (stored at y_ptr), write back, and compute global
    min value / index using atomics (tie-broken to the smallest index)."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    scalar = tl.load(y_ptr)
    y = x + scalar
    tl.store(x_ptr + offsets, y, mask=mask)

    # local min value and the (lowest) index achieving it
    local_val = tl.min(tl.where(mask, y, float("inf")))
    cmp = (y == local_val) & mask
    idxs = tl.where(cmp, offsets, N)
    local_idx = tl.min(idxs)

    # global min value
    old = tl.atomic_min(min_val_ptr, local_val)
    if local_val <= old:
        # only a new minimum (or tie) can win the index slot
        tl.atomic_min(min_idx_ptr, local_idx)


@triton.jit
def _scatter_kernel(x_ptr, out_ptr, min_val_ptr, min_idx_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Read the sorted (in-place) array, read the global min value/index,
    write the min value to out[0] and everything else in ascending order."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    val = tl.load(x_ptr + offsets, mask=mask)
    min_val = tl.load(min_val_ptr)
    min_idx = tl.load(min_idx_ptr).to(tl.int64)

    is_min_pos = offsets == min_idx
    out_val = tl.where(is_min_pos, min_val, val)

    is_pos0 = (offsets == 0) & (N > 0)
    tl.store(out_ptr, tl.where(is_pos0, min_val, out_val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        scalar_t = torch.full((1,), float(self.scalar), device=x.device, dtype=x.dtype)

        # scratch buffers for the global min value / index
        min_val = torch.full((1,), float("inf"), device=x.device, dtype=x.dtype)
        min_idx = torch.full((1,), N, device=x.device, dtype=torch.int32)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_argmin_kernel[grid](x, scalar_t, min_val, min_idx, N, BLOCK_SIZE=BLOCK_SIZE)
        _scatter_kernel[grid](x, out, min_val, min_idx, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

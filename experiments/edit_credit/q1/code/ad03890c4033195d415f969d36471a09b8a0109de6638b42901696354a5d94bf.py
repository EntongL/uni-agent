import torch
import triton
import triton.language as tl


@triton.jit
def _neg_nan_to_num_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # torch.neg(x)
    nx = -x
    # torch.nan_to_num(nx) default: nan->0.0, +inf->max_finite, -inf->min_finite
    # nan_to_num uses nan_to_zero semantics: nan -> 0.0
    # For fp32: max_finite = 3.4028234663852886e+38, min_finite = -3.4028234663852886e+38
    # Use tl.where with isfinite checks
    MAX_F32 = 3.4028234663852886e+38
    MIN_F32 = -3.4028234663852886e+38
    # nan detection: x != x
    is_nan = (nx != nx)
    is_pos_inf = (nx == float("inf"))
    is_neg_inf = (nx == float("-inf"))
    res = tl.where(is_nan, 0.0, nx)
    res = tl.where(is_pos_inf, MAX_F32, res)
    res = tl.where(is_neg_inf, MIN_F32, res)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        # choose grid covering all elements, cap below 65535
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        if total_blocks > 65535:
            # loop approach not needed for typical sizes; clamp grid and use larger block
            # fallback: use a fixed grid with loop
            grid = (65535,)
            _neg_nan_to_num_loop_kernel[(grid,)](x, y, n_elements, BLOCK_SIZE)
        else:
            grid = (total_blocks,)
            _neg_nan_to_num_kernel[grid](x, y, n_elements, BLOCK_SIZE)
        return y


@triton.jit
def _neg_nan_to_num_loop_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    start_pid = tl.program_id(0)
    step = tl.num_programs(0)
    MAX_F32 = 3.4028234663852886e+38
    MIN_F32 = -3.4028234663852886e+38
    for block_start in tl.range(start_pid, tl.cdiv(n_elements, BLOCK_SIZE), step):
        offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X + offsets, mask=mask)
        nx = -x
        is_nan = (nx != nx)
        is_pos_inf = (nx == float("inf"))
        is_neg_inf = (nx == float("-inf"))
        res = tl.where(is_nan, 0.0, nx)
        res = tl.where(is_pos_inf, MAX_F32, res)
        res = tl.where(is_neg_inf, MIN_F32, res)
        tl.store(Y + offsets, res, mask=mask)

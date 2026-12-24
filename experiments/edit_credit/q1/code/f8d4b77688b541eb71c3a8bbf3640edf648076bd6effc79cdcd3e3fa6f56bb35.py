import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_kernel(x_ptr, count_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    nonzero_count = tl.sum((x != 0).to(tl.int32))
    tl.atomic_add(count_ptr, nonzero_count)


@triton.jit
def _fill_false_kernel(out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    result = tl.zeros([BLOCK], dtype=tl.int8)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n_elements = x.numel()
        ndim = x.dim()
        # Count nonzero elements
        count = torch.zeros(1, dtype=torch.int32, device=x.device)
        BLOCK_COUNT = 1024
        grid_count = (triton.cdiv(n_elements, BLOCK_COUNT),)
        _count_nonzero_kernel[grid_count](x, count, n_elements, BLOCK=BLOCK_COUNT)
        num_nonzero = count.item()

        # torch.nonzero on ndim tensor returns shape [num_nonzero, ndim]
        # torch.isinf on int64 returns all False with same shape
        out_shape = (num_nonzero, ndim) if ndim > 1 else (num_nonzero,)
        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        total_out = out.numel()
        BLOCK_FILL = 1024
        grid_fill = (triton.cdiv(total_out, BLOCK_FILL),)
        _fill_false_kernel[grid_fill](out, total_out, BLOCK=BLOCK_FILL)
        return out

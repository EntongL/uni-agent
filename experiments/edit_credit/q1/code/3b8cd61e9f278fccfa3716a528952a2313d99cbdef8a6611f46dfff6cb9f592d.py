import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _median_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n_elements, other=0.0)
    sorted_x = tl.sort(x)
    mid = n_elements // 2
    idx_lo = mid - 1
    idx_hi = mid
    mid_offs = tl.arange(0, BLOCK)
    val_lo = tl.sum(tl.where(mid_offs == idx_lo, sorted_x, 0.0))
    val_hi = tl.sum(tl.where(mid_offs == idx_hi, sorted_x, 0.0))
    result = (val_lo + val_hi) / 2.0
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        tanh_out = torch.empty_like(x)
        BLOCK_TANH = 4096
        grid_tanh = (triton.cdiv(n_elements, BLOCK_TANH),)
        _tanh_kernel[grid_tanh](x, tanh_out, n_elements, BLOCK=BLOCK_TANH, num_warps=8)
        result = torch.empty(1, device=x.device, dtype=x.dtype)
        _median_kernel[(1,)](tanh_out, result, n_elements, BLOCK=524288, num_warps=32)
        return result

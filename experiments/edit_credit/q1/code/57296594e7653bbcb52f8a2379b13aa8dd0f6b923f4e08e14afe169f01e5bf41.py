import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile in range(pid, n_elements, num_progs * BLOCK_SIZE):
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.math.tanh(x)
        tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _median_kernel(data_ptr, result_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    total_n = n_elements
    if total_n % 2 == 0:
        k_low = total_n // 2 - 1
        k_high = total_n // 2
    else:
        k_low = total_n // 2
        k_high = total_n // 2

    # Binary search for (k_low+1)-th smallest value
    lo = -1.0
    hi = 1.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        cnt = 0
        for start in range(0, n_elements, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            vals = tl.load(data_ptr + offs, mask=mask, other=2.0)
            cnt += tl.sum(tl.where(vals <= mid, 1, 0).to(tl.int32))
        if cnt > k_low:
            hi = mid
        else:
            lo = mid
    val_low = hi

    # Binary search for (k_high+1)-th smallest value
    lo = -1.0
    hi = 1.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        cnt = 0
        for start in range(0, n_elements, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            vals = tl.load(data_ptr + offs, mask=mask, other=2.0)
            cnt += tl.sum(tl.where(vals <= mid, 1, 0).to(tl.int32))
        if cnt > k_high:
            hi = mid
        else:
            lo = mid
    val_high = hi

    result = (val_low + val_high) / 2.0
    tl.store(result_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)

        TANH_BLOCK = 1024
        _tanh_kernel[(256,)](x, out, n_elements, BLOCK_SIZE=TANH_BLOCK)

        result = torch.empty(1, device=x.device, dtype=x.dtype)
        MEDIAN_BLOCK = 8192
        _median_kernel[(1,)](out, result, n_elements, BLOCK_SIZE=MEDIAN_BLOCK)
        return result[0]

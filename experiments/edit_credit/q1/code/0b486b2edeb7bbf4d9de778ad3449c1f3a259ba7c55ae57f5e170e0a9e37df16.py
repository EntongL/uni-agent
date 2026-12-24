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
def _bisect_kernel(out_ptr, n_elements, cnt_ptr, result_ptr,
                   BLOCK_SIZE: tl.constexpr, ITER: tl.constexpr):
    """Program 0: bisection of the tanh median, all on-device.

    Each iteration zeros cnt_ptr, has all 256 programs atomic-add their
    <=threshold share (the atomic add is a device-wide barrier: program 0's
    atomic read-back of cnt_ptr therefore observes the fully summed count),
    then program 0 reads that count back and narrows [lo, hi]."""
    pid = tl.program_id(0)
    if pid == 0:
        n = n_elements
        if n % 2 == 1:
            k = n // 2
            need_hi = False
        else:
            k = n // 2 - 1
            need_hi = True

        lo = -1.0
        hi = 1.0
        for _ in range(ITER):
            tl.store(cnt_ptr, 0)
            _count_kernel[(256,)](out, n_elements, lo, cnt_ptr, BLOCK_SIZE=BLOCK_SIZE)
            c = tl.atomic_add(cnt_ptr, 0, sem="acq_rel")
            if c <= k:
                lo = lo + (hi - lo) * 0.5
            else:
                hi = lo + (hi - lo) * 0.5

        if need_hi:
            tl.store(cnt_ptr, 0)
            _count_kernel[(256,)](out, n_elements, hi, cnt_ptr, BLOCK_SIZE=BLOCK_SIZE)
            if tl.atomic_add(cnt_ptr, 0, sem="acq_rel") <= k:
                upper = hi
            else:
                lo2 = hi
                hi2 = 1.0
                for _ in range(ITER):
                    tl.store(cnt_ptr, 0)
                    _count_kernel[(256,)](out, n_elements, lo2, cnt_ptr, BLOCK_SIZE=BLOCK_SIZE)
                    if tl.atomic_add(cnt_ptr, 0, sem="acq_rel") <= k:
                        lo2 = lo2 + (hi2 - lo2) * 0.5
                    else:
                        hi2 = lo2 + (hi2 - lo2) * 0.5
                upper = hi2
            median = (hi + upper) * 0.5
        else:
            median = hi
        tl.store(result_ptr, median.to(tl.float32))


@triton.jit
def _count_kernel(out_ptr, n_elements, threshold, cnt_ptr,
                  BLOCK_SIZE: tl.constexpr):
    """All 256 programs: cnt_ptr += # of their elements that are <= threshold."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    local = tl.zeros((1,), dtype=tl.int32)
    for tile in range(pid, n_elements, num_progs * BLOCK_SIZE):
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        v = tl.load(out_ptr + offs, mask=mask, other=1e30)
        local += tl.sum(tl.where(v <= threshold, 1, 0).to(tl.int32))
    tl.atomic_add(cnt_ptr, local, sem="relaxed")


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)

        BLOCK = 1024
        ITER = 24
        _tanh_kernel[(256,)](x, out, n_elements, BLOCK_SIZE=BLOCK)

        cnt = torch.empty(1, device=x.device, dtype=torch.int32)
        result = torch.empty(1, device=x.device, dtype=x.dtype)
        _bisect_kernel[(1,)](out, n_elements, cnt, result,
                             BLOCK_SIZE=BLOCK, ITER=ITER)

        return result[0]

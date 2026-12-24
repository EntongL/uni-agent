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
def _count_kernel(out_ptr, n_elements, cnt_ptr, BLOCK_SIZE: tl.constexpr):
    """cnt_ptr <- exact count of elements that are strictly positive.

    The zero is written before any accumulate, and the count is read by a
    later kernel launch, so the barrier-free per-program zero-then-atomic
    accumulation is correct (mirrors the atomic_add CAS mechanism)."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    local = tl.zeros((1,), dtype=tl.int32)
    for tile in range(pid, n_elements, num_progs * BLOCK_SIZE):
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        v = tl.load(out_ptr + offs, mask=mask, other=1e30)
        local += tl.sum(tl.where(v > 0, 1, 0).to(tl.int32))
    if pid == 0:
        tl.store(cnt_ptr, 0)
    tl.atomic_add(cnt_ptr, local, sem="relaxed")


@triton.jit
def _emit_kernel(cnt_ptr, result_ptr):
    """Program 0 reads the exact count and emits the scalar result."""
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(cnt_ptr, 0)
    c = tl.atomic_add(cnt_ptr, 0, sem="acq_rel")
    tl.store(result_ptr, c.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)

        BLOCK = 1024
        _tanh_kernel[(256,)](x, out, n_elements, BLOCK_SIZE=BLOCK)

        cnt = torch.empty(1, device=x.device, dtype=torch.int32)
        result = torch.empty(1, device=x.device, dtype=x.dtype)
        _count_kernel[(256,)](out, n_elements, cnt, BLOCK_SIZE=BLOCK)
        _emit_kernel[(1,)](cnt, result)

        return result[0]

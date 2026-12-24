import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_kernel(X, N, mean_ptr, m2_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    m = tl.sum(x, axis=0)
    # E[x^2] term
    ss = tl.sum(x * x, axis=0)
    tl.store(mean_ptr + pid, m)
    tl.store(m2_ptr + pid, ss)


@triton.jit
def _finish_kernel(mean_ptr, m2_ptr, NUM_PROGS, total_n, std_ptr, bool_ptr, BLOCK: tl.constexpr):
    # reduce partial sums across programs
    offs = tl.arange(0, BLOCK)
    mask = offs < NUM_PROGS
    m = tl.sum(tl.load(mean_ptr + offs, mask=mask, other=0.0), axis=0)
    ss = tl.sum(tl.load(m2_ptr + offs, mask=mask, other=0.0), axis=0)
    mean = m / total_n
    # population variance = E[x^2] - mean^2
    var = ss / total_n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    tl.store(std_ptr, std)
    # torch.all(std) over a 0-dim tensor -> bool(std)
    b = std != 0.0
    tl.store(bool_ptr, b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        block_size = 1024
        num_programs = triton.cdiv(n, block_size)
        mean_buf = torch.empty(num_programs, dtype=x.dtype, device=x.device)
        m2_buf = torch.empty(num_programs, dtype=x.dtype, device=x.device)
        std_buf = torch.empty(1, dtype=x.dtype, device=x.device)
        bool_buf = torch.empty(1, dtype=torch.bool, device=x.device)

        _std_kernel[(num_programs,)](x, n, mean_buf, m2_buf, BLOCK_SIZE=block_size)
        # finish block must be a power of two >= num_programs
        finish_block = 1
        while finish_block < num_programs:
            finish_block *= 2
        _finish_kernel[(1,)](mean_buf, m2_buf, num_programs, n, std_buf, bool_buf, BLOCK=finish_block)

        return bool_buf[0]


def get_inputs():
    batch_size = 16
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return []

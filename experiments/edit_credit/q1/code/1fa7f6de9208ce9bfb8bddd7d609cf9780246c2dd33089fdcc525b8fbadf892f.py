import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    # elementwise transform: Y = X * X (fresh output tensor)
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(Y + offs, x * x, mask=mask)


@triton.jit
def _reduce_sum_kernel(X, N, sum_ptr, BLOCK_SIZE: tl.constexpr):
    # partial reduction: one program sums a tile of X
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(sum_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def _finish_kernel(psum, NUM_PROGS, total_n, std_ptr, bool_ptr, BLOCK: tl.constexpr):
    # reduce partial sums across programs and compute population std
    offs = tl.arange(0, BLOCK)
    mask = offs < NUM_PROGS
    # E[x^2] from the squared tensor
    ss = tl.sum(tl.load(psum + offs, mask=mask, other=0.0), axis=0)
    # mean from the original tensor
    sm = tl.sum(tl.load(psum + (BLOCK + offs), mask=mask, other=0.0), axis=0)
    mean = sm / total_n
    # population variance = E[x^2] - mean^2
    var = ss / total_n - mean * mean
    var = tl.maximum(var, 0.0)
    std = tl.sqrt(var)
    tl.store(std_ptr, std)
    # torch.all(std) over a 0-dim tensor -> bool(std)
    tl.store(bool_ptr, std != 0.0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        block_size = 1024
        num_programs = triton.cdiv(n, block_size)
        dev = x.device
        y = torch.empty_like(x)
        psum = torch.empty(2 * num_programs, dtype=x.dtype, device=dev)
        std_buf = torch.empty(1, dtype=x.dtype, device=dev)
        bool_buf = torch.empty(1, dtype=torch.bool, device=dev)

        _square_kernel[(num_programs,)](x, y, n, BLOCK_SIZE=block_size)
        _reduce_sum_kernel[(num_programs,)](y, n, psum, BLOCK_SIZE=block_size)
        _reduce_sum_kernel[(num_programs,)](x, n, psum + num_programs, BLOCK_SIZE=block_size)
        finish_block = 1
        while finish_block < num_programs:
            finish_block *= 2
        _finish_kernel[(1,)](psum, num_programs, n, std_buf, bool_buf, BLOCK=finish_block)

        # torch.all(scalar) is a 0-dim bool tensor
        return bool_buf.reshape(())


def get_inputs():
    batch_size = 16
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return []

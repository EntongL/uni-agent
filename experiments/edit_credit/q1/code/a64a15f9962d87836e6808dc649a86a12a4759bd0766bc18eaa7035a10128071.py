import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(x_ptr, max_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    tl.store(max_ptr + row, tl.max(x, axis=0))


@triton.jit
def _roll_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    src = (cols - 1) % N
    rolled = tl.load(x_ptr + row * N + src, mask=mask, other=0.0)
    tl.store(out_ptr + row * (N + 1) + cols + 1, rolled, mask=mask)


@triton.jit
def _maxcol_kernel(max_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    vals = tl.load(max_ptr + rows, mask=mask, other=0.0)
    tl.store(out_ptr + rows * (N + 1), vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), device=x.device, dtype=x.dtype)
        max_val = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = triton.next_power_of_2(M)
        _amax_kernel[(M,)](x, max_val, N, BLOCK_N=BLOCK_N, num_warps=4)
        _roll_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N, num_warps=4)
        _maxcol_kernel[(triton.cdiv(M, BLOCK_M),)](
            max_val, out, M, N, BLOCK_M=BLOCK_M, num_warps=4
        )
        return out

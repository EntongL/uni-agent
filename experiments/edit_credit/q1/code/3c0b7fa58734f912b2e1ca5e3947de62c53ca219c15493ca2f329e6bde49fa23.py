import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_flip_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements
    # we process column-major flip: out[i, j] = floor(x[M-1-i, N-1-j])
    # Use a 1D grid over rows; each program handles one row of N elements
    i = pid
    # source row is M-1-i
    src_row = M - 1 - i
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # source col is N-1-j
    src_cols = N - 1 - cols
    vals = tl.load(x_ptr + src_row * N + src_cols, mask=mask, other=0.0)
    vals = tl.floor(vals)
    tl.store(out_ptr + i * N + cols, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _floor_flip_kernel[(M,)](x, out, M, N, BLOCK=BLOCK)
        return out

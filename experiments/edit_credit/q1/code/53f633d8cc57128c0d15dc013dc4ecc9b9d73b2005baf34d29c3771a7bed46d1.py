import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr,
                                   M, N, R,
                                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # output row 'row' comes from input row row // R
    in_row = row // R
    block_start = tl.program_id(1) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x_val = tl.load(x_ptr + in_row * N + offsets, mask=mask)
    x_val = tl.maximum(x_val, 0)
    tl.store(out_ptr + row * N + offsets, x_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        M, N = x.shape
        R = self.repeat_times
        out = torch.empty((M * R, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_repeat_interleave_kernel[(M * R, triton.cdiv(N, BLOCK_SIZE))](
            x, out, M, N, R, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

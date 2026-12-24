import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(x_ptr, out_ptr,
                                   R, N,
                                   BLOCK_N: tl.constexpr):
    row_out = tl.program_id(0)
    src_row = row_out // R
    cols = tl.arange(0, BLOCK_N)
    cmask = cols < N
    vals = tl.load(x_ptr + src_row * N + cols, mask=cmask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    tl.store(out_ptr + row_out * N + cols, vals, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = x.shape[1]
        R = self.repeat_times
        out = torch.empty((B * R, N), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(max(1, N))
        grid = (B * R,)
        _repeat_interleave_relu_kernel[grid](
            x, out, R, N,
            BLOCK_N=BLOCK_N,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr,
                                   N_ROWS, N_COLS,
                                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N_COLS
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N_COLS
    x = tl.load(base + cols, mask=mask)
    x = tl.maximum(x, 0.0)
    r2 = row * 2
    obase = out_ptr + r2 * N_COLS
    tl.store(obase + cols, x, mask=mask)
    tl.store(obase + N_COLS + cols, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M * 2, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _relu_repeat_interleave_kernel[(M,)](
            x, out, N, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

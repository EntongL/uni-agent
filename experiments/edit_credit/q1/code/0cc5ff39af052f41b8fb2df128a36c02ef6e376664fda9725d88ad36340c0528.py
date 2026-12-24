import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_interleave_relu_row(OUT, X,
                             R, in_N,
                             BLOCK_N: tl.constexpr):
    # One program per output row. Output row `o` copies input row (o // R), relu'd.
    o = tl.program_id(0)
    src_row = o // R
    cols = tl.arange(0, BLOCK_N)
    nmask = cols < in_N
    val = tl.load(X + src_row * in_N + cols, mask=nmask, other=0.0)
    val = tl.maximum(val, 0.0)
    tl.store(OUT + o * in_N + cols, val, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = int(repeat_times)

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_times
        in_M, in_N = x.shape
        out_M = in_M * R
        out = torch.empty((out_M, in_N), dtype=x.dtype, device=x.device)

        BLOCK_N = max(triton.next_power_of_2(in_N), 1)
        grid = (out_M,)
        _rep_interleave_relu_row[grid](out, x, R, in_N, BLOCK_N=BLOCK_N)
        return out

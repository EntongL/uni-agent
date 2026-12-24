import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(X, OUT,
                                   R,              # repeat_times
                                   in_M,           # input rows
                                   in_N,           # input cols
                                   out_M,          # output rows = in_M * R
                                   NBLK_N,
                                   BLOCK_IN: tl.constexpr,
                                   BLOCK_OUT: tl.constexpr,
                                   LOOP: tl.constexpr,
                                   ):
    pid_in = tl.program_id(0)   # one input row per program
    pid_n = tl.program_id(1)    # column tile

    r = pid_in
    src_row = tl.load(X + r * in_N + pid_n * BLOCK_IN + tl.arange(0, BLOCK_IN),
                      mask=(pid_n * BLOCK_IN + tl.arange(0, BLOCK_IN) < in_N), other=0.0)
    src_row = tl.maximum(src_row, 0.0)

    # input row r maps to output rows [r*R, r*R + R). Loop over R copies, tile of BLOCK_OUT rows each.
    n_copy_tiles = (R + BLOCK_OUT - 1) // BLOCK_OUT
    for t in tl.range(0, n_copy_tiles):
        out_rows_local = t * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
        out_rows = r * R + out_rows_local
        omask = (out_rows < out_M)[:, None] & ((pid_n * BLOCK_IN + tl.arange(0, BLOCK_IN)) < in_N)[None, :]
        val = tl.broadcast_to(src_row[None, :], (BLOCK_OUT, BLOCK_IN))
        tl.store(OUT + out_rows[:, None] * in_N + (pid_n * BLOCK_IN + tl.arange(0, BLOCK_IN))[None, :],
                 val, mask=omask)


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

        BLOCK_IN = max(triton.next_power_of_2(in_N), 1)
        # If in_N <= 1024 a single column tile covers the row; else tile columns.
        NBLK_N = triton.cdiv(in_N, BLOCK_IN) if in_N > 1024 else 1
        if NBLK_N == 1:
            BLOCK_IN = triton.next_power_of_2(in_N)

        BLOCK_OUT = max(triton.next_power_of_2(min(R, 64)), 1)
        LOOP = triton.cdiv(R, BLOCK_OUT)

        grid = (in_M, NBLK_N)
        _repeat_interleave_relu_kernel[grid](
            x, out, R, in_M, in_N, out_M, NBLK_N,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT, LOOP=LOOP,
        )
        return out

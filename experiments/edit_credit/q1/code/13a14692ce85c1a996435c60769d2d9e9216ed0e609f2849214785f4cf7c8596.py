import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr, out_ptr,
    M, N,
    shift_m, shift_n,
    condition,
    BLOCK_SIZE: tl.constexpr,
):
    # out[b, m, n] = clamp(x[(b - shift_m) mod M, (n - shift_n) mod N, w], condition, +inf)
    # for every width index w.  Fully elementwise; iterate the 3-D tensor as a flat
    # grid of programs, looping tiles via num_programs(0).
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    row_start = pid
    for row in tl.range(row_start, M * N, num_progs):
        b = row // N
        m = row % N
        # source indices (undoing the roll shift)
        src_b = (b - shift_m) % M
        src_n = (m - shift_n) % N
        w = tl.arange(0, BLOCK_SIZE)
        offs = (src_b * N + src_n) * BLOCK_SIZE + w
        vals = tl.load(x_ptr + offs)
        vals = tl.where(vals > condition, vals, condition)
        out_offs = (b * N + m) * BLOCK_SIZE + w
        tl.store(out_ptr + out_offs, vals)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        M, N, W = x.shape
        out = torch.empty_like(x)
        shift_m = int(self.shift[0])
        shift_n = int(self.shift[1])
        condition = float(self.condition_tensor)

        # Fixed grid of 256 programs; loop tiles via num_programs(0).
        grid = (256,)
        _where_roll_kernel[grid](
            x, out, M, N, shift_m, shift_n, condition,
            BLOCK_SIZE=W,
        )
        return out

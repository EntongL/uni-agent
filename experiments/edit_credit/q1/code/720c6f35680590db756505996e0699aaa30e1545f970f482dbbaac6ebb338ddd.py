import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, n_rows, n_cols, power,
                     stride_row, total,
                     BLOCK: tl.constexpr):
    # fixed grid of 256 programs, loop tiles with num_programs
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for start in range(0, total, nprog * BLOCK):
        offs = start + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        row = offs // n_cols
        col = offs % n_cols

        x = tl.load(x_ptr + row * stride_row + col, mask=mask, other=0.0)

        # upper triangular mask (diagonal >= 0)
        triu_mask = col >= row
        masked = tl.where(triu_mask & mask, x, 0.0)

        # pow via repeated multiplication (power is an integer-valued scalar)
        acc = tl.full([BLOCK], 1.0, dtype=masked.dtype)
        n_iter = power.to(tl.int32)
        for _ in tl.static_range(0, 16):
            cond = (_ < n_iter)
            acc = tl.where(cond, acc * masked, acc)

        tl.store(out_ptr + row * stride_row + col, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.power = power

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        total = n_rows * n_cols
        grid = (256,)
        _triu_pow_kernel[grid](
            x, out, n_rows, n_cols, self.power, x.stride(0), total,
            BLOCK=1024,
        )
        return out

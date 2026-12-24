import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, n_rows, n_cols, power,
                     stride_row,
                     BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // n_cols
    col = pid % n_cols

    # 2D block of elements for this (row, col) anchor
    offs = col + tl.arange(0, BLOCK)
    mask = offs < n_cols

    x = tl.load(x_ptr + row * stride_row + offs, mask=mask, other=0.0)

    # upper triangular mask (diagonal >= 0)
    triu_mask = offs >= col
    masked = tl.where(triu_mask & mask, x, 0.0)

    # pow via repeated multiplication (power is a scalar float, e.g. 2.0)
    acc = tl.full([BLOCK], 1.0, dtype=masked.dtype)
    n_iter = power.to(tl.int32)
    for _ in tl.static_range(0, 16):
        cond = (_ < n_iter)
        acc = tl.where(cond, acc * masked, acc)

    tl.store(out_ptr + row * stride_row + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.power = power

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        stride_row = x.stride(0)
        grid = (n_rows * n_cols,)
        _triu_pow_kernel[grid](
            x, out, n_rows, n_cols, self.power, stride_row,
            BLOCK=triton.next_power_of_2(max(n_cols, 1)),
        )
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    n_cols,
    total_out,
    repeat_times,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid, total_out, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_out
        row_out = offs // n_cols
        col = offs % n_cols
        row_in = row_out // repeat_times
        x_val = tl.load(x_ptr + row_in * n_cols + col, mask=mask, other=0)
        # torch.remainder(x, d) = x - floor(x / d) * d  (sign of the divisor).
        # Compute the floor quotient explicitly instead of relying on the float
        # % (C fmod) operator, which can be miscompiled for this layout on some
        # targets and produce results off by a full divisor for some signs.
        q = x_val / divisor
        qf = tl.floor(q)
        r = x_val - qf * divisor
        tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super(ModelNew, self).__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        total_out = n_rows * self.repeat_times * n_cols
        out = torch.empty(
            (n_rows * self.repeat_times, n_cols), dtype=x.dtype, device=x.device
        )
        BLOCK = 1024
        grid = (256,)
        _repeat_interleave_remainder_kernel[grid](
            x,
            out,
            n_rows,
            n_cols,
            total_out,
            self.repeat_times,
            self.remainder_divisor,
            BLOCK=BLOCK,
        )
        return out

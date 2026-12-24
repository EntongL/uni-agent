import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    R,          # number of source rows
    C,          # number of columns
    repeats,    # scalar repeat factor (int)
    nan_val,    # value to replace NaN with
    n_rows,     # total output rows = R * repeats
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    col = tl.arange(0, BLOCK)
    col_mask = col < C

    for row in range(pid, n_rows, npg):
        src_row = row // repeats
        x_row = x_ptr + src_row * C + col
        v = tl.load(x_row, mask=col_mask, other=0.0)
        v = tl.where(tl.isnan(v), nan_val, v)
        out_row = out_ptr + row * C + col
        tl.store(out_row, v, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = int(self.repeats)
        nan_val = float(self.nan_to_num)

        if x.dim() == 1:
            R, C = x.shape[0], 1
        else:
            R, C = x.shape[0], x.shape[1]

        n_rows = R * repeats
        out = torch.empty((n_rows, C), device=x.device, dtype=x.dtype)

        if n_rows == 0:
            return out

        BLOCK = triton.next_power_of_2(max(1, C))
        grid = (256,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, R, C, repeats, nan_val, n_rows, BLOCK=BLOCK
        )

        if x.dim() == 1:
            return out[:, 0]
        return out

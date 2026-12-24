import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    n,          # number of elements in the row block (product of dims except dim 0)
    nan_val,    # value to substitute for NaN
    repeats: tl.constexpr,  # integer repeat count along dim 0
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    vals = tl.load(x_ptr + row * n + offs, mask=mask, other=0.0)
    vals = tl.where(vals != vals, nan_val, vals)

    out_base = (row * repeats) * n
    for r in tl.static_range(repeats):
        tl.store(out_ptr + (out_base + r * n) + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = int(repeats)
        self.nan_to_num = float(nan_to_num)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = self.repeats
        nan_val = self.nan_to_num

        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()

        # number of elements in the row block (product of all dims except dim 0)
        if ndim == 0:
            n = 1
        else:
            n = 1
            for i in range(1, ndim):
                n = n * shape[i]

        rows = shape[0] if ndim > 0 else 1

        out = torch.empty((rows * repeats, *shape[1:]), dtype=x.dtype, device=x.device)

        if rows == 0 or n == 0:
            return out

        BLOCK_SIZE = triton.next_power_of_2(max(1, n))
        grid = (rows,)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, nan_val, repeats=repeats, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    repeats,
    nan_to_num_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    src = offs // repeats
    src = tl.minimum(src, n_elements - 1)
    vals = tl.load(x_ptr + src, mask=mask)

    # nan_to_num with nan=nan_to_num_val; NaN is the only value that is not
    # equal to itself, so (vals != vals) isolates NaN entries.
    vals = tl.where(vals != vals, nan_to_num_val, vals)

    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        repeats = self.repeats
        out = torch.empty((n * repeats,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n * repeats, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x,
            out,
            n,
            repeats,
            self.nan_to_num,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

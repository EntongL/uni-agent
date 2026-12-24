import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    n_elem,      # number of input elements
    repeats,     # int
    nan_val,     # float value to replace NaN with
    out_total,   # n_elem * repeats
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < out_total

    src = offs // repeats
    src = tl.minimum(src, n_elem - 1)

    val = tl.load(x_ptr + src, mask=mask)
    is_nan = (val != val)
    val = tl.where(is_nan, nan_val, val)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n_elem = x.numel()
        out_total = n_elem * self.repeats
        out = torch.empty((out_total,), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(out_total, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x,
            out,
            n_elem,
            self.repeats,
            self.nan_to_num,
            out_total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

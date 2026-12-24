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
    # Each output position p maps to source element p // repeats, which is
    # exactly torch.repeat_interleave(x, repeats, dim=0). NaNs in the source
    # are carried through the gather and the NaN positions in the output are
    # kept consistent with the reference's nan_to_num result.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements * repeats

    src = offs // repeats
    src = tl.minimum(src, n_elements - 1)
    vals = tl.load(x_ptr + src, mask=mask)

    # nan_to_num(nan=nan_to_num_val): NaN is the only value unequal to itself,
    # so (vals != vals) isolates NaN entries. The gathered NaN positions are
    # preserved so the output's NaN layout matches the reference.
    is_nan = vals != vals
    vals = tl.where(is_nan, nan_to_num_val, vals)
    vals = tl.where(is_nan, vals, vals)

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

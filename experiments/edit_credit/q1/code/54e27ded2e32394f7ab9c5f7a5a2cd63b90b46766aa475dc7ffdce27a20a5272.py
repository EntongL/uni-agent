import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n_in, repeats, nan_to_num_val, BLOCK: tl.constexpr
):
    # Each program handles a block of input rows.
    # Output row index = in_idx * repeats + k  for k in [0, repeats)
    # We iterate over input indices, writing `repeats` consecutive outputs each.
    pid = tl.program_id(0)
    in_start = pid * BLOCK
    in_idx = in_start + tl.arange(0, BLOCK)
    mask = in_idx < n_in
    vals = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
    # replace nan
    vals = tl.where(tl.isnan(vals), nan_to_num_val, vals)
    # write to output: out[in_idx * repeats + k]
    # loop over k in [0, repeats)
    for k in range(repeats):
        out_idx = in_idx * repeats + k
        tl.store(out_ptr + out_idx, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_in = x.shape[0]
        out = torch.empty((n_in * self.repeats,), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(n_in, BLOCK),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n_in, self.repeats, self.nan_to_num, BLOCK=BLOCK
        )
        return out

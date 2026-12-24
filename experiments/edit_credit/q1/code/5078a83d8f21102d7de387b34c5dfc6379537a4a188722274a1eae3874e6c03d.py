import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, n, repeats, nan_to_num,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles BLOCK source elements
    src_idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = src_idx < n
    vals = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    # replace nan with nan_to_num
    vals = tl.where(tl.isnan(vals), nan_to_num, vals)
    # write repeats consecutive outputs per source element
    # out layout: for src i, outputs at [i*repeats, (i+1)*repeats)
    out_idx = src_idx * repeats + tl.arange(0, BLOCK) * 0  # base
    # we need to store repeats values; loop over repeat slots
    for r in tl.range(0, repeats):
        tl.store(out_ptr + src_idx * repeats + r, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.shape[0]
        out = torch.empty((n * self.repeats,), dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = (triton.cdiv(n, BLOCK),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num,
            BLOCK=BLOCK,
        )
        return out

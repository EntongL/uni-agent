import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr, x_len, repeats, nan_to_num, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    # each program handles a slice of the input length
    for i in range(pid * BLOCK, x_len, tl.num_programs(0) * BLOCK):
        idx = tl.arange(0, BLOCK)
        mask = idx < x_len
        vals = tl.load(x_ptr + i + idx, mask=mask, other=0.0)
        # nan_to_num: replace NaN with nan_to_num
        vals = tl.where(tl.isnan(vals), nan_to_num, vals)
        # write repeats copies to output at (i + idx) * repeats
        for r in range(repeats):
            tl.store(out_ptr + (i + idx) * repeats + r, vals, mask=mask)


def _launch(x, repeats, nan_to_num, out):
    x_len = x.shape[0]
    BLOCK = 128
    grid = (1,)
    _repeat_interleave_nan_to_num_kernel[grid](
        x, out, x_len, repeats, nan_to_num, BLOCK=BLOCK,
        num_warps=4,
    )


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        out = torch.empty((x_len * self.repeats,), device=x.device, dtype=x.dtype)
        _launch(x, self.repeats, self.nan_to_num, out)
        return out

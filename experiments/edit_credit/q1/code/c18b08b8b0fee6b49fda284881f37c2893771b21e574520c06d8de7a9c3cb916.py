import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    n,
    repeats,
    nan_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    # each output element repeats its source element `repeats` times along dim 0
    src = offs // repeats
    val = tl.load(x_ptr + src, mask=mask)
    # NaN != NaN is the portable NaN test; inf == inf so inf is preserved
    val = tl.where(val != val, nan_val, val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = self.repeats
        nan_val = self.nan_to_num
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, repeats, nan_val, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

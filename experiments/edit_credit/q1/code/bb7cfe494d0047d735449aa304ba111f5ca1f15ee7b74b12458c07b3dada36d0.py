import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_nan_kernel(
    x_ptr,
    out_ptr,
    N,            # number of input elements
    repeats,      # scalar repeat factor (dim=0)
    nan_val,      # value to substitute for NaN
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * repeats
    # out index -> input index via repeat_interleave along dim 0
    src = offs // repeats
    src_mask = mask & (src < N)
    x = tl.load(x_ptr + src, mask=src_mask)
    # nan_to_num: replace NaN with nan_val (torch defaults: posinf=+inf, neginf=-inf)
    x = tl.where(x != x, nan_val, x)
    tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(N * self.repeats, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N * self.repeats, BLOCK_SIZE),)
        _repeat_nan_kernel[grid](
            x, out, N, self.repeats, self.nan_to_num, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

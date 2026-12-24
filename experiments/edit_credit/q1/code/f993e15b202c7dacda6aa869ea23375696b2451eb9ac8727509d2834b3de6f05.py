import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    N,            # number of input elements (x.numel())
    R,            # repeats
    nan_to_num,   # value to substitute for NaN
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N * R
    src_idx = offs // R
    val = tl.load(x_ptr + src_idx, mask=mask)
    # replace NaN with nan_to_num (NaN != NaN)
    val = tl.where(val != val, nan_to_num, val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        R = self.repeats
        out = torch.empty(N * R, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N * R, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, N, R, self.nan_to_num, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

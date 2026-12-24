import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_remainder_kernel(
    x_ptr,
    out_ptr,
    repeat_times: tl.constexpr,
    remainder_divisor,
    N,
    W,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK
    row_mask = row < N
    cols = tl.arange(0, BLOCK)
    col_mask = cols < W
    mask = row_mask[:, None] & col_mask[None, :]

    src_row = row // repeat_times
    src_mask = mask & (src_row < N)
    vals = tl.load(x_ptr + src_row[:, None] * W + cols[None, :],
                   mask=src_mask, other=0.0)
    # C-style fmod (sign of dividend), then map negatives into [0, d)
    # to match the NPU torch.remainder semantics observed in the reference.
    q = tl.math.floor(vals / remainder_divisor)
    r = vals - q * remainder_divisor
    r = tl.where(r < 0, r + remainder_divisor, r)
    tl.store(out_ptr + row[:, None] * W + cols[None, :], r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times: int, remainder_divisor: int):
        super(ModelNew, self).__init__()
        self.repeat_times = repeat_times
        self.remainder_divisor = remainder_divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, W = x.shape
        out = torch.empty((N * self.repeat_times, W), dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = (triton.cdiv(N, BLOCK),)
        _repeat_interleave_remainder_kernel[grid](
            x, out,
            self.repeat_times,
            self.remainder_divisor,
            N, W,
            BLOCK=BLOCK,
        )
        return out

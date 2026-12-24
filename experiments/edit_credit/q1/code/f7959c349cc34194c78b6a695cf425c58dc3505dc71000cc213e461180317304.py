import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    N,
    repeats,
    nan_repl,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # output position j comes from input position j // repeats
    src = offs // repeats
    src = tl.minimum(src, N - 1)
    xmask = mask & (src < N)

    vals = tl.load(x_ptr + src, mask=xmask, other=0.0)

    # replace NaN with nan_repl (keep +/-inf); NaN is the only value != itself
    vals = tl.where(vals != vals, nan_repl, vals)

    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = self.repeats
        nan_repl = self.nan_to_num

        N = x.numel() * repeats
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        if N == 0:
            return out

        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x,
            out,
            N,
            repeats,
            nan_repl,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

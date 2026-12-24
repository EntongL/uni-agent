import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    X,
    Out,
    n_out,
    repeats,
    nan_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out

    # repeat_interleave(dim=0): out[o] = x[o // repeats]
    src_idx = offs // repeats
    x = tl.load(X + src_idx, mask=mask)

    # nan_to_num: replace NaN with nan_val (inf handling not needed for this op)
    x = tl.where(tl.math.isnan(x), nan_val, x)

    tl.store(Out + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        repeats = self.repeats
        nan_val = self.nan_to_num

        out_shape = list(x.shape)
        out_shape[0] = out_shape[0] * repeats
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n_out = out.numel()

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n_out, repeats, nan_val, BLOCK_SIZE=BLOCK_SIZE
        )
        return out

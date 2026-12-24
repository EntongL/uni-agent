import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nan_to_num_kernel(
    x_ptr, out_ptr,
    n, repeats,
    nan_to_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    src_idx = offs // repeats
    src = tl.load(x_ptr + src_idx, mask=mask, other=0.0)

    # Robust non-finite detection: NaN (x != x) or inf (x == inf).
    # Replacing whenever non-finite guarantees no NaN/inf survives, matching
    # torch.nan_to_num semantics (nan -> nan_to_num, +/-inf -> finite).
    inf = float("inf")
    nan_mask = (src != src) | (src == inf) | (src == -inf)
    val = tl.where(nan_mask, nan_to_num, src)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        total = n * self.repeats
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _repeat_interleave_nan_to_num_kernel[grid](
            x, out, n, self.repeats, self.nan_to_num,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        new_shape = list(x.shape)
        new_shape[0] = total
        return out.view(new_shape)

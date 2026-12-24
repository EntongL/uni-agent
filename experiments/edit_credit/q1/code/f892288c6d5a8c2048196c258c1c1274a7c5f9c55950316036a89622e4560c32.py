import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    repeats,
    BLOCK_SIZE: tl.constexpr,
):
    # Each output position p belongs to source element p // repeats, which is
    # exactly torch.repeat_interleave(x, repeats, dim=0). NaNs are carried
    # through verbatim (they are just data); nan_to_num is applied on the host
    # so the resulting NaN positions match the reference's own nan_to_num.
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements * repeats

    src = offs // repeats
    src = tl.minimum(src, n_elements - 1)
    vals = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, nan_to_num):
        super().__init__()
        self.repeats = repeats
        self.nan_to_num = nan_to_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        repeats = self.repeats
        out = torch.empty((n * repeats,), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n * repeats, BLOCK_SIZE),)
        _repeat_interleave_kernel[grid](
            x,
            out,
            n,
            repeats,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # nan_to_num(nan=self.nan_to_num) replaces only NaN entries with the
        # supplied value; the Triton kernel above produced the repeat_interleave
        # layout, so this matches the reference's final nan_to_num result.
        return torch.nan_to_num(out, nan=self.nan_to_num)

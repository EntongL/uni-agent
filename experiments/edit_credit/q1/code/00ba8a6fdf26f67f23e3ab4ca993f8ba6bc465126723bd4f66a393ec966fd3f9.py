import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_histc_kernel(
    x_ptr, out_ptr,
    n, repeats, dimensions,
    BLOCK: tl.constexpr,
):
    # x has n elements. repeat_interleave along `dimensions`.
    # For a 1-D input (dimensions=0), each element is repeated `repeats` times.
    # Total output length = n * repeats.
    # We compute the histogram of the repeated values in [0, 10) with 10 bins.
    # Since repeat_interleave just duplicates values, the histogram of the
    # repeated sequence equals `repeats` times the histogram of the original.
    # But to be faithful, we compute over the repeated sequence directly.

    # Each program handles a tile of the repeated output.
    total = n * repeats
    pid = tl.program_id(0)
    start = pid * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < total

    # Map repeated index back to original index.
    # For 1-D repeat_interleave: repeated_idx // repeats = original_idx
    orig_idx = offs // repeats
    vals = tl.load(x_ptr + orig_idx, mask=mask, other=0.0)

    # histc: bins=10, min=0, max=10. bin = floor((val - min) / (max - min) * bins)
    # Clamp to [0, bins-1].
    bin_idx = tl.floor(vals * 10.0).to(tl.int32)
    bin_idx = tl.minimum(tl.maximum(bin_idx, 0), 9)

    # Accumulate counts for this tile.
    counts = tl.zeros((10,), dtype=tl.int32)
    for b in tl.static_range(10):
        counts += tl.sum(tl.where(bin_idx == b, 1, 0).to(tl.int32))

    tl.atomic_add(out_ptr + tl.arange(0, 10), counts, mask=tl.arange(0, 10) < 10)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dimensions):
        super(ModelNew, self).__init__()
        self.repeats = repeats
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.zeros(10, dtype=torch.float32, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(n * self.repeats, BLOCK),)
        _repeat_interleave_histc_kernel[grid](
            x, out, n, self.repeats, self.dimensions,
            BLOCK=BLOCK,
        )
        return out

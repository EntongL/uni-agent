import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    repeats,
    dim,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # x: [rows, cols]; out: [rows, cols]
    # For each (r, c): sum over k in [0, repeats) of x[r, c + k]
    # where the interleave index = c*repeats + k, so x index = c + k.
    # Output shape after repeat_interleave along dim=1 is [rows, cols*repeats].
    # nansum over that dim collapses each group of `repeats` back to one.
    r = tl.program_id(0)
    c = tl.program_id(1)
    if r < rows and c < cols:
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        # each group of `repeats` consecutive x values sums to out[c]
        # group c covers x indices [c*repeats, c*repeats + repeats)
        base = c * repeats
        offs = tl.arange(0, BLOCK_C)
        mask = offs < repeats
        vals = tl.load(x_ptr + r * cols + base + offs, mask=mask, other=0.0)
        # nansum: treat nan as 0
        vals = tl.where(tl.math.isnan(vals), 0.0, vals)
        s = tl.sum(vals, axis=0)
        tl.store(out_ptr + r * cols + c, s)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        repeats = self.repeats
        dim = self.dim
        if dim == 0:
            # interleave along rows: out has rows*repeats rows, same cols
            # nansum over dim=0 collapses each group of `repeats` rows
            rows = x.shape[0]
            cols = x.shape[1]
            out = torch.empty((rows, cols), dtype=x.dtype, device=x.device)
            BLOCK_R = max(1, triton.next_power_of_2(repeats))
            grid = (rows, cols)
            _repeat_interleave_nansum_kernel[grid](
                x, out, rows, cols, repeats, dim,
                BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_R,
                num_warps=1,
            )
            return out
        else:
            rows = x.shape[0]
            cols = x.shape[1]
            out = torch.empty((rows, cols), dtype=x.dtype, device=x.device)
            BLOCK_C = max(1, triton.next_power_of_2(repeats))
            grid = (rows, cols)
            _repeat_interleave_nansum_kernel[grid](
                x, out, rows, cols, repeats, dim,
                BLOCK_R=BLOCK_C, BLOCK_C=BLOCK_C,
                num_warps=1,
            )
            return out

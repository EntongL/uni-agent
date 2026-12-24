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
    BLOCK: tl.constexpr,
):
    # x: [rows, cols]; out: [rows, cols]
    # For each (r, c): out[r, c] = nansum over k in [0, repeats) of x[r, c + k]
    r = tl.program_id(0)
    c = tl.program_id(1)
    if r < rows and c < cols:
        base = c * repeats
        offs = tl.arange(0, BLOCK)
        mask = offs < repeats
        vals = tl.load(x_ptr + r * cols + base + offs, mask=mask, other=0.0)
        # nansum: treat nan as 0 (nan != nan)
        vals = tl.where(vals != vals, 0.0, vals)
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
        rows = x.shape[0]
        cols = x.shape[1]
        out = torch.empty((rows, cols), dtype=x.dtype, device=x.device)
        BLOCK = max(1, triton.next_power_of_2(repeats))
        grid = (rows, cols)
        _repeat_interleave_nansum_kernel[grid](
            x, out, rows, cols, repeats,
            BLOCK=BLOCK,
            num_warps=1,
        )
        return out

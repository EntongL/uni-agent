import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(x_ptr, out_ptr, numel, mask_value, BLOCK: tl.constexpr):
    # out_ptr layout: [0, grid) = per-block sum, [grid, 2*grid) = per-block count.
    # Use grid (= numel / BLOCK, rounded up) as the stride between the two
    # halves so writes stay inside the 2*grid-sized buffer.
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    sel = vals >= mask_value
    tl.store(out_ptr + pid, tl.sum(tl.where(sel, vals, 0.0)))
    tl.store(out_ptr + grid + pid, tl.sum(tl.where(sel, 1.0, 0.0)))


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        partial = torch.empty(2 * grid[0], device=x.device, dtype=torch.float32)
        _masked_select_mean_kernel[grid](
            x, partial, numel, self.mask_value, BLOCK=BLOCK
        )
        total = partial[:grid[0]].sum()
        count = partial[grid[0]:].sum()
        # Reference returns torch.mean(torch.masked_select(x, mask)), a 0-dim
        # scalar tensor. Return the matching 0-dim scalar.
        return (total / count).reshape(())

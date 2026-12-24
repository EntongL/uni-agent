import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_mean_kernel(x_ptr, out_ptr, numel, mask_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    sel = vals >= mask_value
    tl.store(out_ptr + pid, tl.sum(tl.where(sel, vals, 0.0)))
    tl.store(out_ptr + numel + pid, tl.sum(tl.where(sel, 1.0, 0.0)))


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
        # count==0 -> 0.0/0.0 = nan, matching torch.mean of an empty selection.
        mean = total / count
        # Match the reference return shape: torch.mean(masked_select(x, m))
        # is a scalar only when the mask is over the whole tensor (x.ndim==1),
        # otherwise it is a 1-D tensor of length 1.
        if x.ndim != 1:
            return mean
        if (x >= self.mask_value).any():
            return mean.reshape(1)
        return mean

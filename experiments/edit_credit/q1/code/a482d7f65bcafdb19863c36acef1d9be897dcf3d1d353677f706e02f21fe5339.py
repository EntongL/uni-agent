import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_nan_to_num_kernel(x_ptr, out_ptr, n, nan_replacement, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # Replace NaN in input with 0 so the running sum stays finite.
    x = tl.where(tl.isnan(x), 0.0, x)
    acc = tl.cumsum(x, axis=0)
    # Apply nan_to_num to the result to match the reference.
    acc = tl.where(tl.isnan(acc), nan_replacement, acc)
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, dtype, nan_replacement):
        super().__init__()
        self.dim = dim
        self.dtype = dtype
        self.nan_replacement = nan_replacement

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _cumsum_nan_to_num_kernel[grid](
            x, out, n, self.nan_replacement, BLOCK=BLOCK,
        )
        return out

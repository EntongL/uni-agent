import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_clamp_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # inclusive cumsum along the flattened dim
    c = tl.cumsum(x, axis=0)
    c = tl.minimum(tl.maximum(c, 0.0), 1.0)
    tl.store(out_ptr + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _cumsum_clamp_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

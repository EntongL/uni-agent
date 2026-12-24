import torch
import triton
import triton.language as tl


@triton.jit
def _multiply_clamp_kernel(x_ptr, out_ptr, n_elements, multiplier, min_clamp, max_clamp, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * multiplier
    y = tl.minimum(tl.maximum(y, min_clamp), max_clamp)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier, min_clamp, max_clamp):
        super().__init__()
        self.multiplier = multiplier
        self.min_clamp = min_clamp
        self.max_clamp = max_clamp

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _multiply_clamp_kernel[grid](
            x, out, n_elements,
            self.multiplier, self.min_clamp, self.max_clamp,
            BLOCK=BLOCK,
        )
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    eq = (x == y).to(tl.float32)
    # clamp to [0,1] (eq is already 0/1, but mirror reference)
    clamped = tl.maximum(tl.minimum(eq, 1.0), 0.0)
    tl.store(out_ptr + offsets, clamped, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.float32)
        x = x.contiguous()
        y = y.contiguous()
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_clamp_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

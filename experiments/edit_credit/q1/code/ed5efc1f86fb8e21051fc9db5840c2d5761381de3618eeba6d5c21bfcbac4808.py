import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_fwd_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    hit = tl.where(x == y, 1.0, 0.0)
    clamped = tl.clamp(hit, 0.0, 1.0)
    tl.store(out_ptr + offsets, clamped, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold=0.0):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x, y):
        xc = x.contiguous()
        yc = y.contiguous()
        out = torch.empty_like(xc, dtype=torch.float32)
        n_elements = xc.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_clamp_fwd_kernel[grid](xc, yc, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(x_ptr, out_ptr, n_elements, threshold, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    ge = (x >= threshold).to(tl.float32)
    out = ge * multiplier
    tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super(ModelNew, self).__init__()
        self.threshold = float(threshold)
        self.multiplier = float(multiplier)

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x, dtype=torch.float32)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _ge_mul_kernel[grid](x, out, n, self.threshold, self.multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(x_ptr, out_ptr, n_elements, threshold, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    ge = (x >= threshold).to(tl.float32)
    y = ge * multiplier
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super().__init__()
        self.threshold = float(threshold)
        self.multiplier = float(multiplier)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        if n_elements == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_mul_kernel[grid](x, out, n_elements, self.threshold, self.multiplier, BLOCK_SIZE=BLOCK_SIZE)
        return out

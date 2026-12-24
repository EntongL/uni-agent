import torch
import triton
import triton.language as tl


@triton.jit
def _gt_sin_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    gt = (x > threshold).to(tl.float32)
    y = tl.sin(gt)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gt_sin_kernel[grid](x, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_gt_kernel(x_ptr, out_ptr, threshold, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.ceil(x)
    res = (c > threshold).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _ceil_gt_kernel[grid](x, out, self.threshold, n, BLOCK=BLOCK)
        return out

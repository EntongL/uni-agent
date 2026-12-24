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
    x = tl.math.ceil(x)
    result = (x > threshold).to(tl.int8)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _ceil_gt_kernel[grid](x, out, self.threshold, n, BLOCK=BLOCK)
        return out

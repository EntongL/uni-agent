import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    c1 = tl.load(w1_ptr + tl.minimum(offs, 0), mask=mask, other=0.0)
    c2 = tl.load(w2_ptr + tl.minimum(offs, 0), mask=mask, other=0.0)
    y1 = tl.where(x > 0, x, c1 * x)
    y2 = tl.where(y1 > 0, y1, c2 * y1)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (1,)
        _prelu_kernel[grid](
            x, self.prelu1.weight, self.prelu2.weight, out, n,
            BLOCK=BLOCK,
        )
        return out

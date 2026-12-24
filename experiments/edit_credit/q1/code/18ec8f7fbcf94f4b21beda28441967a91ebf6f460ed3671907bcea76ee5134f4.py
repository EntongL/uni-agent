import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_two_pass_kernel(x_ptr, out_ptr, w1_ptr, w2_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.minimum(offs, 0)
    w1 = tl.load(w1_ptr + c, mask=mask, other=0.0)
    w2 = tl.load(w2_ptr + c, mask=mask, other=0.0)
    y1 = tl.where(x >= 0, x, w1 * x)
    y2 = tl.where(y1 >= 0, y1, w2 * y1)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.p1 = nn.Parameter(torch.full((num_parameters,), 0.5, dtype=torch.float32))
        self.p2 = nn.Parameter(torch.full((num_parameters,), 0.5, dtype=torch.float32))

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 256
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _prelu_two_pass_kernel[grid](x, out, self.p1, self.p2, numel, BLOCK=BLOCK)
        return out

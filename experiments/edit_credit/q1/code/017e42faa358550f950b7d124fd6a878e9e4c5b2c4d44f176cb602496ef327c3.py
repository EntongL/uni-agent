import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr, num_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    w1 = tl.load(w1_ptr, mask=mask, other=0.0)
    y1 = tl.where(x > 0, x, x * w1)
    w2 = tl.load(w2_ptr, mask=mask, other=0.0)
    y2 = tl.where(y1 > 0, y1, y1 * w2)
    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_elements = x.numel()
        BLOCK = 256
        grid = (1,)
        _prelu_kernel[grid](
            x, self.prelu1.weight, self.prelu2.weight, out, num_elements,
            BLOCK=BLOCK, num_warps=1,
        )
        return out

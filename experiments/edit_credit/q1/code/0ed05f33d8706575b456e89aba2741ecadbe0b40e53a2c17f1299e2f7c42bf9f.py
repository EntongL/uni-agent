import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr, n_elements,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask)
    w1 = tl.load(w1_ptr + 0)
    w2 = tl.load(w2_ptr + 0)

    # PReLU(x) = max(0, x) + w * min(0, x)
    y1 = tl.maximum(x, 0.0) + w1 * tl.minimum(x, 0.0)
    y2 = tl.maximum(y1, 0.0) + w2 * tl.minimum(y1, 0.0)

    tl.store(out_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.num_parameters = num_parameters
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _prelu_kernel[grid](x, w1, w2, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

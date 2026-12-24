import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, out_ptr, C, n_total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_total
    x = tl.load(x_ptr + offs, mask=mask)
    c = (offs // C) % C
    w = tl.load(w_ptr + c, mask=mask)
    out = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        n_total = x.numel()
        C = self.prelu1.weight.shape[0]
        w1 = self.prelu1.weight
        w2 = self.prelu2.weight
        x1 = torch.empty_like(x)
        x2 = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_total, BLOCK_SIZE),)
        _prelu_kernel[grid](x, w1, x1, C, n_total, BLOCK_SIZE=BLOCK_SIZE)
        _prelu_kernel[grid](x1, w2, x2, C, n_total, BLOCK_SIZE=BLOCK_SIZE)
        return x2

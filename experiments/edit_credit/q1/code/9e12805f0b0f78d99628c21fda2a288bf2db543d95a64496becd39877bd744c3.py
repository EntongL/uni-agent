import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _double_prelu_kernel(x_ptr, y_ptr, w1_ptr, w2_ptr, N, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    ch = (offs // C) % C
    w1 = tl.load(w1_ptr + ch, mask=mask)
    w2 = tl.load(w2_ptr + ch, mask=mask)
    # First PReLU stage: prelu1(x) = where(x > 0, x, w1 * x)
    y1 = tl.where(x > 0, x, w1 * x)
    # Second PReLU stage: prelu2(y1) = where(y1 > 0, y1, w2 * y1)
    y2 = tl.where(y1 > 0, y1, w2 * y1)
    tl.store(y_ptr + offs, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        shape = x.shape
        C = self.prelu1.weight.shape[0]
        N = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _double_prelu_kernel[grid](x_flat, out, self.prelu1.weight, self.prelu2.weight, N, C, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(shape)

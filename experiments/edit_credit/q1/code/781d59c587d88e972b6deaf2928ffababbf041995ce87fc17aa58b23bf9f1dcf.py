import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, y_ptr, w_ptr, N, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    ch = (offs // C) % C
    w = tl.load(w_ptr + ch, mask=mask)
    y = tl.where(x > 0, x, w * x)
    tl.store(y_ptr + offs, y, mask=mask)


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
        out1 = torch.empty_like(x_flat)
        out2 = torch.empty_like(x_flat)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _prelu_kernel[grid](x_flat, out1, self.prelu1.weight, N, C, BLOCK_SIZE=BLOCK_SIZE)
        _prelu_kernel[grid](out1, out2, self.prelu2.weight, N, C, BLOCK_SIZE=BLOCK_SIZE)
        return out2.reshape(shape)

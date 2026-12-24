import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(x_ptr, p0, p1, p2, p3, p4, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    # sum the 5 scalar params loaded individually from their own pointers
    total = tl.load(p0) + tl.load(p1) + tl.load(p2) + tl.load(p3) + tl.load(p4)
    y = y + total
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1)
        n = x2d.numel()
        out = torch.empty_like(x2d)

        p0, p1, p2, p3, p4 = self.param_list

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _tanh_add_kernel[grid](x2d, p0, p1, p2, p3, p4, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)

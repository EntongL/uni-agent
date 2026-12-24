import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_plus_kernel(x_ptr, out_ptr, p0, p1, p2, p3, p4, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x) + tl.load(p0) + tl.load(p1) + tl.load(p2) + tl.load(p3) + tl.load(p4)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        pl = self.param_list
        _tanh_plus_kernel[grid](x, out,
                                pl[0], pl[1], pl[2], pl[3], pl[4],
                                n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_add_params_kernel(x_ptr, p0, p1, p2, p3, p4, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    y = y + p0
    y = y + p1
    y = y + p2
    y = y + p3
    y = y + p4
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.contiguous().view(-1)
        N = x2.numel()
        BLOCK_SIZE = 256
        grid = triton.cdiv(N, BLOCK_SIZE)

        p0 = self.param_list[0].item()
        p1 = self.param_list[1].item()
        p2 = self.param_list[2].item()
        p3 = self.param_list[3].item()
        p4 = self.param_list[4].item()

        out = torch.empty_like(x2)
        _tanh_add_params_kernel[(grid,)](x2, p0, p1, p2, p3, p4, out, N, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(orig_shape)

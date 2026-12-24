import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add5_kernel(x_ptr, out_ptr, p0, p1, p2, p3, p4,
                      N,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(2.0 * x)
    # tanh(x) = (e - 1) / (e + 1)
    t = (e - 1.0) / (e + 1.0)
    s = p0 + p1 + p2 + p3 + p4
    tl.store(out_ptr + offs, t + s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        N = x2.numel()
        out = torch.empty_like(x2)
        ps = self.param_list
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_add5_kernel[grid](x2, out,
                                ps[0].item(), ps[1].item(), ps[2].item(),
                                ps[3].item(), ps[4].item(),
                                N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)

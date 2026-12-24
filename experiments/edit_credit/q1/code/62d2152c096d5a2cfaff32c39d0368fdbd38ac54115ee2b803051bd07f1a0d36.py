import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add5_kernel(x_ptr, out_ptr, params_ptr,
                      N,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(2.0 * x)
    # tanh(x) = (e - 1) / (e + 1)
    t = (e - 1.0) / (e + 1.0)
    s = tl.load(params_ptr + 0, mask=mask)
    s += tl.load(params_ptr + 1, mask=mask)
    s += tl.load(params_ptr + 2, mask=mask)
    s += tl.load(params_ptr + 3, mask=mask)
    s += tl.load(params_ptr + 4, mask=mask)
    tl.store(out_ptr + offs, t + s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        N = x2.numel()
        params = torch.cat([p.reshape(1) for p in self.param_list]).to(x2.dtype)
        out = torch.empty_like(x2)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_add5_kernel[grid](x2, out, params, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)

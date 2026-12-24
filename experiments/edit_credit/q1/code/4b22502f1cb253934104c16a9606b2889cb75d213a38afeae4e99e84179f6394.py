import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(x_ptr, p_ptr, out_ptr, N, P, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    # scalar offset = sum of P params, read via 1-D offset [0, P)
    poffs = tl.arange(0, P)
    pvals = tl.load(p_ptr + poffs)
    total = tl.sum(pvals, 0)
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

        pvals = torch.cat([p.reshape(-1) for p in self.param_list])
        P = pvals.numel()

        # flatten pvals to contiguous 1-D buffer for scalar-param load
        pbuf = pvals.reshape(-1).contiguous()

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _tanh_add_kernel[grid](x2d, pbuf, out, n, P, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)

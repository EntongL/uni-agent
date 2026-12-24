import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(x_ptr, t_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    t = tl.load(t_ptr + row * N + cols, mask=mask, other=0.0)
    x = tl.minimum(x, t)
    x = tl.where(mask, x, float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = tl.where(mask, e, 0.0)
    result = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        torch.manual_seed(0)
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _min_softmax_kernel[(x.shape[0],)](x, self.tensor1, out, N, BLOCK_N=BLOCK_N)
        return out

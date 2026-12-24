import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_scatter_kernel(x_ptr, t1_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    t1 = tl.load(t1_ptr + offs, mask=mask, other=0.0)
    y = x * t1
    max_val = tl.max(y, axis=0)
    max_idx = tl.argmax(y, axis=0)
    y = tl.where(offs == max_idx, 1.0, y)
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, scatter_dim):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.scatter_dim = scatter_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _mul_scatter_kernel[(x.shape[0],)](
            x, self.tensor1, out, N, BLOCK=BLOCK
        )
        return out

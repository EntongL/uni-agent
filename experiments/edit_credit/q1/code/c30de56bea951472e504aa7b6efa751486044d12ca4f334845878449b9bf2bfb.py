import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, N, dim, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    y = e / e_sum
    # unsqueeze along dim: output shape inserts a 1 at position dim
    if dim == 0:
        tl.store(Out + cols, y, mask=mask)
    elif dim == 1:
        tl.store(Out + row * N + cols, y, mask=mask)
    else:
        tl.store(Out + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_unsqueeze_kernel[(M,)](
            x, out, N, self.dim, BLOCK_N=BLOCK_N,
        )
        return torch.unsqueeze(out, dim=self.dim)

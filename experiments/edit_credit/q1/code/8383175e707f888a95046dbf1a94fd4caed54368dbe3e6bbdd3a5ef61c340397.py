import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_last_dim_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each program loops over rows with tl.num_programs(0).
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    for row in range(pid, M, npg):
        base = X + row * N
        out_base = Out + row * N

        x = tl.load(base + offs, mask=mask, other=-float("inf"))
        x_max = tl.max(x, axis=0)
        x_max = tl.where(x_max == -float("inf"), 0.0, x_max)
        e = tl.exp(x - x_max)
        denom = tl.sum(e, axis=0)
        y = e / denom
        tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = torch.clone(x)
        N = x.shape[-1]
        out = torch.empty_like(x)
        # Flatten leading dims into rows; softmax is applied along the last dim.
        x2d = x.reshape(-1, N)
        out2d = out.reshape(-1, N)
        M = x2d.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_last_dim_kernel[(256,)](x2d, out2d, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _floor_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Elementwise floor: out[i] = floor(x[i])
    i = tl.program_id(0)
    idx = i * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    tl.store(Out + idx, tl.floor(tl.load(X + idx, mask=mask)), mask=mask)


def _floor(x, dim_size):
    out = torch.empty_like(x)
    N = x.numel()
    _floor_kernel[(1,)](x, out, N, BLOCK=128)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        return [_floor(x, self.dim_size) for _ in range(self.dim_size)]

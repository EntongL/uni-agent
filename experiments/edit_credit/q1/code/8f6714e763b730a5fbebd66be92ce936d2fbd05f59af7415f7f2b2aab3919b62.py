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


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        D = self.dim_size
        # Reference: torch.stack([floor(x)] * D, dim=1) on 1-D x -> shape (1, D, N).
        # The floor is computed in the Triton kernel below.
        floored = torch.empty_like(x)
        _floor_kernel[(1,)](x, floored, N, BLOCK=128)
        return torch.stack([floored] * D, dim=1)

import torch
import triton
import triton.language as tl


@triton.jit
def _floor_kernel(X, Out, N, BLOCK: tl.constexpr):
    # Elementwise floor: out[n] = floor(x[n]). Grid of N programs.
    n = tl.program_id(0)
    if n < N:
        tl.store(Out + n, tl.floor(tl.load(X + n)))


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        floored = torch.empty_like(x)
        _floor_kernel[(N,)](x, floored, N, BLOCK=128)
        # Reference: torch.stack([floor(x)] * D, dim=1) -> (1, D, N).
        # Each of the D stacked copies is the floored row [1, 2, 3].
        return floored.unsqueeze(0).expand(1, self.dim_size, N).contiguous()

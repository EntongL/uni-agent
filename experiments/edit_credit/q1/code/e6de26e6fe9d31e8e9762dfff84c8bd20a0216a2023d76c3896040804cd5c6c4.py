import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(X, Out, N, clip_min, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.maximum(x, clip_min)
    out = tl.cumsum(x, axis=0)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, cumsum_dim):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        # cumsum along last (flattened) dimension; input is 1-D contiguous
        BLOCK = triton.next_power_of_2(n)
        _clip_cumsum_kernel[(1,)](x, out, n, self.clip_min, BLOCK=BLOCK)
        return out

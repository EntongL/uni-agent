import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Out, N, BLOCK: tl.constexpr):
    # load the whole vector (N is small, e.g. 5)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.log(x)
    # inclusive cumsum along the vector
    result = tl.cumsum(y, axis=0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        # choose a block size that is a power of two >= n
        block = 16
        while block < n:
            block *= 2
        _log_cumsum_kernel[(1,)](x, out, n, BLOCK=block)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Out, N):
    offs = tl.arange(0, N)
    vals = tl.load(X + offs)
    result = tl.cumsum(tl.log(vals), axis=0)
    tl.store(Out + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.shape[0]
        # round up to next power of 2
        tile = 1
        while tile < n:
            tile *= 2
        _log_cumsum_kernel[(1,)](x, out, tile)
        return out

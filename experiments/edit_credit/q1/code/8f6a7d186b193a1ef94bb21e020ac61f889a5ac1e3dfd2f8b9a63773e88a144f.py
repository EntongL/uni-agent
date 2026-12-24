import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask, other=1.0)
    result = tl.cumsum(tl.log(vals), axis=0)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.shape[0]
        if n <= 128:
            block_size = 128
        elif n <= 256:
            block_size = 256
        elif n <= 512:
            block_size = 512
        elif n <= 1024:
            block_size = 1024
        else:
            block_size = 2048
        _log_cumsum_kernel[(1,)](x, out, n, BLOCK_SIZE=block_size)
        return out

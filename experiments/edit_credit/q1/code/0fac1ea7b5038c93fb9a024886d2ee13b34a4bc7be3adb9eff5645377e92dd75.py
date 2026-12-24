import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    x = tl.load(X + idx, mask=mask)
    x = tl.log(x)
    result = tl.cumsum(x, axis=0)
    tl.store(OUT + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        out = torch.empty_like(x)
        BLOCK_SIZE = 16
        _log_cumsum_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out

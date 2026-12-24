import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # load the whole vector (N is small, e.g. 5)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.log(x)
    # inclusive cumsum along the vector
    result = tl.cumsum(y, axis=0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        # choose a block size that is a power of 2 >= N
        BLOCK = 16
        while BLOCK < N:
            BLOCK *= 2
        _log_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out

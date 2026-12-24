import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rsqrt_kernel(X, Out, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + offs)
    result = tl.rsqrt(tl.log2(x))
    tl.store(Out + offs, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _log2_rsqrt_kernel[(1,)](x, out, BLOCK=16)
        return out

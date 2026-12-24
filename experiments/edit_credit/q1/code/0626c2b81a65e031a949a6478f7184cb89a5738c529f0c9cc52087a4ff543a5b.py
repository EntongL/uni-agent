import torch
import triton
import triton.language as tl


@triton.jit
def _abs_digamma_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    x = tl.abs(x)
    # shift by fixed 8 so that y = x + 8 >= 8
    y = x + 8.0
    # sum_{k=0}^{7} 1/(x + k), scalar unrolled
    inv_sum = (1.0 / x + 1.0 / (x + 1.0) + 1.0 / (x + 2.0)
               + 1.0 / (x + 3.0) + 1.0 / (x + 4.0) + 1.0 / (x + 5.0)
               + 1.0 / (x + 6.0) + 1.0 / (x + 7.0))
    # asymptotic expansion for psi(y), y >= 8
    w = y
    w2 = w * w
    psi = tl.log(w) - 1.0 / (2.0 * w) - 1.0 / (12.0 * w2) \
        + 1.0 / (120.0 * w2 * w2) - 1.0 / (252.0 * w2 * w2 * w2) \
        + 1.0 / (240.0 * w2 * w2 * w2 * w2)
    result = psi - inv_sum
    tl.store(Out + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _abs_digamma_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

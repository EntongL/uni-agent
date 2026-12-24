import torch
import triton
import triton.language as tl


@triton.jit
def _log1p_round_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(1.0 + x)
    y = tl.math.round_rn(y)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 128
        grid = (triton.cdiv(n, block),)
        _log1p_round_kernel[grid](x, out, n, BLOCK=block)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    isneg = tl.isneginf(x)
    result = tl.where(isneg, tl.full([BLOCK], 1.0, dtype=x.dtype),
                      tl.full([BLOCK], 0.0, dtype=x.dtype))
    out = tl.math.tanh(result.to(x.dtype))
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _isneginf_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

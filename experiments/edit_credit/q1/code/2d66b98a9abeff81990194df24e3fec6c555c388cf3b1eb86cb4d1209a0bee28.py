import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    isneg = tl.where(x == float('-inf'), 1.0, 0.0)
    # tanh of 0 or 1
    # tanh(0)=0, tanh(1)=0.7615941559557649
    out = tl.where(isneg == 1.0, 0.7615941559557649, 0.0)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = ((n + BLOCK - 1) // BLOCK,)
        _isneginf_tanh_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

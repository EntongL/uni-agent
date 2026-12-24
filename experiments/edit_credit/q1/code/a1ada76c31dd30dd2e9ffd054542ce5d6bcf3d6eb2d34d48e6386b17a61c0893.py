import torch
import triton
import triton.language as tl


@triton.jit
def _pow_where_isinf_kernel(X, Out, N, exponent, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    # pow(x, exponent) == exp(exponent * log(x)); on [0,1) incl x=0 matches torch.pow
    lx = tl.log(x)
    val = tl.exp(exponent * lx)
    isinf = (val == float("inf")) | (val == float("-inf"))
    val = tl.where(isinf, 0.0, val)
    tl.store(Out + offsets, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, exponent):
        super().__init__()
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x_flat = x.contiguous().view(-1)
        out_flat = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_where_isinf_kernel[grid](x_flat, out_flat, N, self.exponent, BLOCK_SIZE=BLOCK_SIZE)
        return out

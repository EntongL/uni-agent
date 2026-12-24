import torch
import triton
import triton.language as tl


@triton.jit
def _exp_nan_to_num_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.exp(x)
    # nan_to_num default: nan -> 0, +inf -> max, -inf -> -min
    y = tl.where(tl.isnan(y), 0.0, y)
    y = tl.where(y == float('inf'), 3.4028234663852886e+38, y)
    y = tl.where(y == float('-inf'), -3.4028234663852886e+38, y)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _exp_nan_to_num_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

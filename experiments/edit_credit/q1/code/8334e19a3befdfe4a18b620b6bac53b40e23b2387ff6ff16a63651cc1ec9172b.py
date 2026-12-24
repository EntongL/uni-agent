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
    y = tl.where(y == y, y, 0.0)
    y = tl.where(y < float("inf"), y, 0.0)
    y = tl.where(y > float("-inf"), y, 0.0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = ((n + BLOCK - 1) // BLOCK,)
        _exp_nan_to_num_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out

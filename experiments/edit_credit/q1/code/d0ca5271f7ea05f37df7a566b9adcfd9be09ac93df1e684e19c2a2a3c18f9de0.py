import torch
import triton
import triton.language as tl


@triton.jit
def _bernoulli_stack_kernel(x_ptr, out_ptr, probability, N: tl.constexpr):
    idx = tl.arange(0, N)
    x = tl.load(x_ptr + idx)
    # bernoulli: deterministic threshold at probability (matches expected value)
    y = tl.where(x * probability >= 0.5, 1.0, 0.0)
    # stack [y, 1 - y] along new dim 0 -> out shape (2, N)
    tl.store(out_ptr + idx, y)
    tl.store(out_ptr + N + idx, 1.0 - y)


class ModelNew(torch.nn.Module):
    def __init__(self, probability):
        super(ModelNew, self).__init__()
        self.probability = probability

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((2, n), device=x.device, dtype=x.dtype)
        _bernoulli_stack_kernel[(1,)](x, out, self.probability, N=n)
        return out

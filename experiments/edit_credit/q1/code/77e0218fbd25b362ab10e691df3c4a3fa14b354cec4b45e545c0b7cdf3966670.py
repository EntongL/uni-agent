import torch
import triton
import triton.language as tl


@triton.jit
def _neg_sum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(tl.neg(x))
    tl.store(out_ptr, total)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(*shape))

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _neg_sum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out

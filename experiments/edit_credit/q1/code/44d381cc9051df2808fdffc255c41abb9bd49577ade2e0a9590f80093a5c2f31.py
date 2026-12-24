import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_l1_kernel(x_ptr, target_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr, mask=mask, other=0.0)
    diff = tl.abs(x - t)
    total = tl.sum(diff, axis=0)
    result = total / N
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size=1):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        out = torch.empty((), device=x.device, dtype=x.dtype)
        N = x.numel()
        BLOCK = triton.next_power_of_2(N)
        _tril_l1_kernel[(1,)](x, target, out, N, BLOCK=BLOCK)
        return out

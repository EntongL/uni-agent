import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_mean_kernel(x_ptr, out_ptr, n, add_value, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(x, axis=0)
    mean_val = total / n.to(tl.float32)
    result = mean_val + add_value
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, add_value, mean_value):
        super().__init__()
        self.add_value = add_value
        self.mean_value = mean_value

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[self.mean_value]
        out = torch.empty((1,), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n)
        _add_mean_kernel[(1,)](x, out, n, self.add_value, BLOCK=BLOCK)
        return out

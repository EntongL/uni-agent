import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_mean_kernel(x_ptr, add_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    add_value = tl.load(add_ptr)
    x = x + add_value
    total = tl.sum(x, axis=0)
    result = total / n
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, add_value, mean_value):
        super().__init__()
        self.add_value = add_value
        self.mean_value = mean_value

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[self.mean_value]
        out = torch.empty((), device=x.device, dtype=x.dtype)
        add_tensor = torch.as_tensor(self.add_value, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(n)
        _add_mean_kernel[(1,)](x, add_tensor, out, n, BLOCK=BLOCK)
        return out

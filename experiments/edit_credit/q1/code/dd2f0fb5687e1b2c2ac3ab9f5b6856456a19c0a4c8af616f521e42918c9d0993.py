import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kl_kernel(x_ptr, target_ptr, out_ptr, numel, batch_size, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    silu = x * tl.sigmoid(x)
    total = tl.sum(t * (tl.log(t + 1e-12) - silu))
    tl.store(out_ptr, total / batch_size)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        numel = x.numel()
        batch_size = x.shape[0]
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _silu_kl_kernel[(1,)](x, target, out, numel, batch_size,
                              BLOCK=triton.next_power_of_2(numel))
        return out

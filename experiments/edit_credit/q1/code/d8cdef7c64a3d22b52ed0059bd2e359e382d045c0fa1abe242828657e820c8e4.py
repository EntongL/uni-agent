import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kl_kernel(x_ptr, target_ptr, out_ptr, num_classes, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < num_classes
    x = tl.load(x_ptr + row * num_classes + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + row * num_classes + offs, mask=mask, other=0.0)
    silu = x * tl.sigmoid(x)
    tl.store(out_ptr + row, tl.sum(t * (tl.log(t + 1e-12) - silu)))


@triton.jit
def _finalize_kernel(partial_ptr, out_ptr, batch_size):
    tl.store(out_ptr, tl.load(partial_ptr) / batch_size)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        batch_size = x.shape[0]
        num_classes = x.shape[1]
        partial = torch.empty(batch_size, device=x.device, dtype=x.dtype)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _silu_kl_kernel[(batch_size,)](x, target, partial, num_classes,
                                       BLOCK=triton.next_power_of_2(num_classes))
        _finalize_kernel[(1,)](partial, out, batch_size)
        return out

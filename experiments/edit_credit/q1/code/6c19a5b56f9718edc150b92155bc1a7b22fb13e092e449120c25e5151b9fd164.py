import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mse_loss_log1p_kernel(x_ptr, y_ptr, out_ptr, counter_ptr, numel, nprog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
    for base in range(0, numel, step * BLOCK):
        offs = base + pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        diff = x - y
        acc += diff * diff
    tl.atomic_add(out_ptr, tl.sum(acc))
    done = tl.atomic_add(counter_ptr, 1)
    if done == nprog - 1:
        total = tl.load(out_ptr)
        loss = total / numel
        tl.store(out_ptr, tl.log(1.0 + loss))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        BLOCK = 1024
        nprog = 256
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        counter = torch.zeros((), device=x.device, dtype=torch.int32)
        _mse_loss_log1p_kernel[(nprog,)](x, y, out, counter, numel, nprog, BLOCK=BLOCK)
        return out

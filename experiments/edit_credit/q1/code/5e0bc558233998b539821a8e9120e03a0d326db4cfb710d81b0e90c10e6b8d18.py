import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(x_ptr, t_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=torch.float32)
    base = tl.program_id(0) * BLOCK_SIZE
    while base < total:
        m = base + offs < total
        x = tl.load(x_ptr + base + offs, mask=m)
        t = tl.load(t_ptr + base + offs, mask=m)
        e = tl.abs(tl.where(m, -x, 0.0) - tl.where(m, t, 0.0))
        acc += e
        base += tl.num_programs(0) * BLOCK_SIZE
    acc = tl.where(acc != 0.0, acc, 0.0)
    tl.store(out_ptr, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        t = target.contiguous()
        total = x.numel()
        BLOCK_SIZE = 1024
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _neg_l1_kernel[(1,)](x, t, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out / total

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_block_kernel(xp, tp, outp, numel):
    # single scalar-atomic reduction kernel (no .item(), portable 2.x/3.x)
    s = tl.zeros((), dtype=tl.float32)
    for i in range(0, numel):
        x = tl.load(xp + i)
        t = tl.load(tp + i)
        s += tl.abs(-x - t)
    tl.atomic_add(outp, s)
    tl.store(outp + 1, tl.cast(1, tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        numel = x.numel()
        out = torch.empty(2, dtype=torch.float32, device=x.device)
        out.zero_()
        _neg_l1_block_kernel[(1,)](x, target, out, numel)
        loss = out[0] / out[1]
        return loss

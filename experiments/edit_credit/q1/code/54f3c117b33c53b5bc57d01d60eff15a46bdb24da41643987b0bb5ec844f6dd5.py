import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kldiv_kernel(X, Target, Acc, C, N, BLOCK: tl.constexpr):
    # Reference: loss = mean over all elements of target * (log(target) - sigmoid(x)).
    # Each program handles a full row (batch) of C classes.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    cmask = offs < C
    block_sum = 0.0
    for b in range(pid, N, num):
        base = b * C
        raw = tl.load(X + base + offs, mask=cmask, other=0.0)
        sig = tl.sigmoid(raw)
        target = tl.load(Target + base + offs, mask=cmask, other=0.0)
        # target comes from softmax so it is > 0; guard log(0) just in case.
        t = tl.where(target > 0.0, target, 1.0)
        term = t * (tl.log(t) - sig)
        term = tl.where(cmask, term, 0.0)
        block_sum += tl.sum(term, axis=0)
    tl.atomic_add(Acc, block_sum)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        N, C = x.shape
        total = N * C
        device = x.device
        acc = torch.zeros(1, device=device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(C)
        grid = (256,)
        _sigmoid_kldiv_kernel[grid](x, target, acc, C, N, BLOCK=BLOCK, num_warps=4)
        return acc[0] / total

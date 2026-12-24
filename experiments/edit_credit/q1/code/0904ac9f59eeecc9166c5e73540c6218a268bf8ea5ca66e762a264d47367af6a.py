import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(x_ptr, acc_ptr, out_ptr, n, count, nprog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        if count == 0:
            tl.store(acc_ptr, tl.zeros((), dtype=tl.float32))
    total = tl.zeros((), dtype=tl.float32)
    for start in range(pid, n, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        total += tl.sum(loss)
    tl.atomic_add(acc_ptr, total / n)
    if pid == 0:
        tl.store(out_ptr, tl.load(acc_ptr))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._count = 0

    def forward(self, x):
        n = x.numel()
        acc = torch.zeros(1, device=x.device, dtype=torch.float32)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (256,)
        _smooth_l1_loss_kernel[grid](x, acc, out, n, self._count, 256, BLOCK=BLOCK)
        self._count += 1
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(x_ptr, part_ptr, n, nprog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    for start in range(pid, n, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        loss = tl.where(ax < 1.0, 0.5 * x * x, ax - 0.5)
        total += tl.sum(loss)
    tl.store(part_ptr + pid, total)


@triton.jit
def _reduce_kernel(part_ptr, out_ptr, nprog, n, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    mask = idx < nprog
    v = tl.load(part_ptr + idx, mask=mask, other=0.0)
    tl.store(out_ptr, tl.sum(v) / n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        nprog = 256
        part = torch.empty(nprog, device=x.device, dtype=torch.float32)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        _partial_kernel[(nprog,)](x, part, n, nprog, BLOCK=BLOCK)
        _reduce_kernel[(1,)](part, out, nprog, n, BLOCK=1024)
        return out

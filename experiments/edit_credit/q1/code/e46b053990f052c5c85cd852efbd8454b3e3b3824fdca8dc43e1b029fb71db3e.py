import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_partial_kernel(X, PARTIAL, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        loss = tl.where(ax <= 1.0, 0.5 * x * x, ax - 0.5)
        acc += loss
    tl.store(PARTIAL + pid, tl.sum(acc, axis=0))


@triton.jit
def _smooth_l1_reduce_kernel(PARTIAL, OUT, NUM, INV_N, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for o in range(0, NUM, BLOCK):
        i = o + tl.arange(0, BLOCK)
        m = i < NUM
        total += tl.load(PARTIAL + i, mask=m, other=0.0)
    tl.store(OUT, tl.sum(total, axis=0) * INV_N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._partial = None

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device
        if self._partial is None or self._partial.device != dev:
            self._partial = torch.empty((256,), device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _smooth_l1_partial_kernel[(256,)](x, self._partial, n, BLOCK=256)
        _smooth_l1_reduce_kernel[(1,)](self._partial, out, 256, 1.0 / n, BLOCK=256)
        return out


if __name__ == "__main__":
    pass

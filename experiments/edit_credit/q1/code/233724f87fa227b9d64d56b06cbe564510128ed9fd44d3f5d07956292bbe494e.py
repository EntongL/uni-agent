import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(X, PARTIAL, OUT, N, INV_N, BLOCK: tl.constexpr):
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
    if pid == 0:
        total = tl.zeros((BLOCK,), dtype=tl.float32)
        for o in range(0, num, BLOCK):
            i = o + tl.arange(0, BLOCK)
            m = i < num
            total += tl.load(PARTIAL + i, mask=m, other=0.0)
        tl.store(OUT, tl.sum(total, axis=0) * INV_N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._buf = None

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device
        if self._buf is None or self._buf.device != dev:
            self._buf = torch.empty((257,), device=dev, dtype=torch.float32)
        out = self._buf
        _smooth_l1_kernel[(256,)](x, out, out + 256, n, 1.0 / n, BLOCK=256)
        return out[256]


if __name__ == "__main__":
    pass

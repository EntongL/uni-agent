import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(X, OUT, N, INV_N, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        loss = tl.where(ax <= 1.0, 0.5 * x * x, ax - 0.5)
        total += loss
    tl.store(OUT, tl.sum(total, axis=0) * INV_N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _smooth_l1_loss_kernel[(1,)](x, out, n, 1.0 / n, BLOCK=256)
        return out


if __name__ == "__main__":
    pass

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_kernel(X, OUT, N, BLOCK: tl.constexpr):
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
    # block reduce
    tl.store(OUT + pid, tl.sum(acc, axis=0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device
        out = torch.empty((256,), device=dev, dtype=torch.float32)
        grid = (256,)
        _smooth_l1_loss_kernel[grid](x, out, n, BLOCK=256)
        total = torch.sum(out)
        return total / n


if __name__ == "__main__":
    pass

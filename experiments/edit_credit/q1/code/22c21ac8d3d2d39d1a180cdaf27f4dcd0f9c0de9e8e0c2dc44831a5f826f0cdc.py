import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_loss_mean_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Exact mean reduction of F.smooth_l1_loss(x, y) over an N-element tensor.
    # grid: (256,) fixed; each program loops tiles over N with a per-program
    # offset (tl.program_id(0)) so the full range is covered once, and writes
    # the mean to OUT[0].  Elementwise math mirrors the reference
    # (F.smooth_l1_loss default, reduction='mean'):
    #     d = |x - y|;  loss = 0.5*d^2 - 0.5   if d < 1 else d
    #     mean = sum(loss) / N
    base = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for i in tl.range(0, N, BLOCK_SIZE * tl.num_programs(0)):
        offs = i + base + tl.arange(0, BLOCK_SIZE)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0)
        y = tl.load(Y + offs, mask=m, other=0.0)
        d = tl.abs(x - y)
        loss = tl.where(d < 1.0, 0.5 * d * d - 0.5, d)
        loss = tl.where(m, loss, 0.0)
        acc += loss
    tl.atomic_add(OUT + tl.zeros((), tl.int32), tl.sum(acc) / N.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = torch.split(x, self.split_size, dim=1)
        out = []
        for xi in x:
            xi = xi.contiguous()
            target = torch.rand_like(xi)
            N = xi.numel()
            out_t = torch.zeros(1, device=xi.device, dtype=torch.float32)
            BLOCK = max(16, triton.next_power_of_2(min(1024, max(1, N))))
            _smooth_l1_loss_mean_kernel[(256,)](xi, target, out_t, N, BLOCK_SIZE=BLOCK)
            out.append(out_t[0])
        return out

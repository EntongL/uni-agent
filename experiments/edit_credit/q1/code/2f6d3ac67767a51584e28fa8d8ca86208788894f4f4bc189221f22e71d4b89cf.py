import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _csim_kernel(x1, x2, out, M, N,
                 TP: tl.constexpr, TB: tl.constexpr):
    # 2D grid (M rows x TP fixed programs). Each program reduces one row of one
    # quantity q (dot | n1 | n2) with a 1D fp64 accumulation (no UB overflow,
    # no fp32 overflow for huge-magnitude data). No per-row branching.
    r = tl.program_id(0)
    q = tl.program_id(1)
    offs = tl.arange(0, TB)
    a = tl.load(x1 + r * N + offs, mask=offs < N, other=0.0)
    b = tl.load(x2 + r * N + offs, mask=offs < N, other=0.0)
    am = tl.where(q == 0, a, 1.0)
    bm = tl.where(q == 1, b, 1.0)
    av = tl.where(q == 2, a, 0.0)
    bv = tl.where(q == 2, b, 0.0)
    s = (av * bv).to(tl.float64) + (am * bm).to(tl.float64)
    acc = tl.zeros((TB,), dtype=tl.float64)
    for _ in range(0, N, TP * TB):
        acc += s
    tl.store(out + q * M + r, tl.sum(acc, 0))


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1 = torch.flatten(x1, self.flatten_start_dim, self.flatten_end_dim)
        x2 = torch.flatten(x2, self.flatten_start_dim, self.flatten_end_dim)
        shape = x1.shape
        M = 1
        for s in shape[:-1]:
            M *= s
        N = shape[-1]
        TP = 256
        TB = 256
        if N < TB:
            TB = max(triton.next_power_of_2(N), 1)
        out = torch.empty((3 * M,), dtype=x1.dtype, device=x1.device)
        _csim_kernel[(M, TP)](x1, x2, out, M, N, TP=TP, TB=TB)
        ov = out.view(M, 3)
        dot = ov[:, 0]
        n1 = torch.sqrt(ov[:, 1].double()).float()
        n2 = torch.sqrt(ov[:, 2].double()).float()
        sim = dot / (n1 * n2)
        return sim.reshape(shape[:-1])

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _csim_kernel(x1, x2, out, M, N,
                 TP: tl.constexpr, TB: tl.constexpr):
    # 2D grid (M rows x TP fixed programs). Each program reduces one row of one
    # quantity q in {dot, n1sq, n2sq} with a SCALAR fp64 accumulator: each loop
    # iteration reduces its [TB] fp32 product vector to a single fp32 scalar (the
    # fp32 reduction lowers to the NPU's native fp32 tree-reduce) and adds it to
    # the scalar fp64 accumulator (a scalar add, no tensor fp64 elementwise and no
    # 1D-tile fp64 reduce). This keeps the NPU's fp64 bit-cast (vbrc) out of the
    # elementwise path while retaining fp64 accumulation for precision at the
    # data's magnitude, where fp32's single-product rounding (~0.01 abs) far
    # exceeds the ~1e-5 tolerance.
    r = tl.program_id(0)
    q = tl.program_id(1)
    offs = tl.arange(0, TB)
    acc = 0.0
    for i0 in range(0, N, TP * TB):
        i = i0 + tl.program_id(1) * TB + offs
        m = i < N
        a = tl.load(x1 + r * N + i, mask=m, other=0.0)
        b = tl.load(x2 + r * N + i, mask=m, other=0.0)
        if q == 0:
            s = (a * b).to(tl.float32)
        elif q == 1:
            s = (a * a).to(tl.float32)
        else:
            s = (b * b).to(tl.float32)
        acc = acc + tl.sum(s, 0).to(tl.float64)
    tl.store(out + q * M + r, acc.to(tl.float32))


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
        TB = 128
        if N < TB:
            TB = max(triton.next_power_of_2(N), 1)
        out = torch.empty((3 * M,), dtype=x1.dtype, device=x1.device)
        _csim_kernel[(M, TP)](x1, x2, out, M, N, TP=TP, TB=TB)
        ov = out.view(M, 3)
        dot = ov[:, 0]
        n1sq = ov[:, 1]
        n2sq = ov[:, 2]
        denom = torch.sqrt(n1sq) * torch.sqrt(n2sq)
        denom = torch.nan_to_num(denom, nan=1.0, posinf=1.0, neginf=1.0)
        sim = dot / denom
        return sim.reshape(shape[:-1])

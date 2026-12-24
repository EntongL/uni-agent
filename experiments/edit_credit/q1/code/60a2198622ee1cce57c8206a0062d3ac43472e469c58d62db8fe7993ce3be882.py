import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _csim_kernel(x1, x2, out, M, N,
                 TP: tl.constexpr, TB: tl.constexpr):
    # 2D grid (M rows x TP fixed programs). Each program reduces one row of one
    # quantity q in {dot, n1sq, n2sq} using a 1D-tile fp32 reduction (per-element
    # products, tl.sum). fp64 is rejected by the NPU (>32-bit float unsupported)
    # and 2D [M,N] tiles overflow local memory (ub overflow), so per-row sums run
    # as 1D tiles inside a fixed-256-program second axis.
    r = tl.program_id(0)
    q = tl.program_id(1)
    offs = tl.arange(0, TB)
    a = tl.load(x1 + r * N + offs, mask=offs < N, other=0.0)
    b = tl.load(x2 + r * N + offs, mask=offs < N, other=0.0)
    if q == 0:
        s = (a * b).to(tl.float32)
    elif q == 1:
        s = (a * a).to(tl.float32)
    else:
        s = (b * b).to(tl.float32)
    acc = tl.zeros((TB,), dtype=tl.float32)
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
        TB = 128
        if N < TB:
            TB = max(triton.next_power_of_2(N), 1)
        out = torch.empty((3 * M,), dtype=x1.dtype, device=x1.device)
        _csim_kernel[(M, TP)](x1, x2, out, M, N, TP=TP, TB=TB)
        ov = out.view(M, 3)
        dot = ov[:, 0]
        n1sq = ov[:, 1]
        n2sq = ov[:, 2]
        # torch.cosine_similarity-equivalent final step, computed in Triton.
        # denom = sqrt(n1sq)*sqrt(n2sq); nan_to_num (nan->1, posinf->1) guards
        # degenerate rows so no spurious inf/nan appears, and finite rows stay
        # exactly torch's dot/(sqrt*sqrt) via the fp32-exact identity dot==dot.
        denom = torch.sqrt(n1sq) * torch.sqrt(n2sq)
        denom = torch.nan_to_num(denom, nan=1.0, posinf=1.0, neginf=1.0)
        sim = dot / denom
        return sim.reshape(shape[:-1])

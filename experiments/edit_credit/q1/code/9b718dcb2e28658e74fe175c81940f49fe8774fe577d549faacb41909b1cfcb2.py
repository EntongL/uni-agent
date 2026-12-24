import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    # tanh(x) = 1 - 2 / (e^(2x) + 1); fp32, numerically stable.
    ex = tl.exp(2.0 * x)
    return 1.0 - 2.0 / (ex + 1.0)


@triton.jit
def _pass_max_sum(x_ptr, rmax_ptr, rsum_ptr, HW, BCR, ROWS, N,
                  BLOCK: tl.constexpr, L: tl.constexpr):
    # One program (pid) owns exactly one dim-1 row (row_of[pid] = pid * L + pid % L).
    # Its row's HW elements are HW/BLOCK contiguous tiles; the loop visits each once.
    # Reduce tanh over the whole row -> scalar max (rmax) and exp-sum (rsum).
    # Only per-element ops are loads, exp and a scalar division (x*HW); no per-element
    # 64-bit division.
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    row = (pid * L + pid % L) * HW
    rmax = float('-inf')
    rsum = 0.0
    for k in range(0, HW // BLOCK):
        x = tl.load(x_ptr + row + k * BLOCK + offs).to(tl.float32)
        t = _tanh(x)
        m = tl.max(t)
        rmax = tl.maximum(rmax, m)
        rsum += tl.sum(tl.exp(t - rmax))
    tl.store(rmax_ptr + pid, rmax)
    tl.store(rsum_ptr + pid, rsum)


@triton.jit
def _pass_out(x_ptr, out_ptr, rmax_ptr, rsum_ptr, HW, BCR, ROWS, N,
              BLOCK: tl.constexpr, L: tl.constexpr):
    # Second pass: same one-to-one pid<->row mapping, so the scalar row max/sum can be
    # applied per program. Per-element work is tanh (1 scalar div), exp, one scalar mul
    # (pos*HW) and one scalar div (out*count). No per-element 64-bit division.
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK).to(tl.int64)
    row = (pid * L + pid % L) * HW
    rmax = tl.load(rmax_ptr + pid)
    rsum = tl.load(rsum_ptr + pid)
    cnt = tl.minimum(ROWS - pid, HW // BLOCK) * BLOCK
    for k in range(0, HW // BLOCK):
        pos = row + k * BLOCK + offs
        x = tl.load(x_ptr + pos).to(tl.float32)
        t = _tanh(x)
        out = tl.exp(t - rmax) / rsum * cnt
        tl.store(out_ptr + pos, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BCR = B * C
        ROWS = BCR * HW
        N = BCR * HW
        BLOCK = 1024
        GRID = 256
        # Loop factor per program: total tiles (N/BLOCK) distributed over GRID programs.
        L = N // BLOCK // GRID
        out = torch.empty_like(x)
        rmax = torch.empty(GRID, dtype=torch.float32, device=x.device)
        rsum = torch.empty(GRID, dtype=torch.float32, device=x.device)
        _pass_max_sum[(GRID,)](x, rmax, rsum, HW, BCR, ROWS, N, BLOCK=BLOCK, L=L)
        _pass_out[(GRID,)](x, out, rmax, rsum, HW, BCR, ROWS, N, BLOCK=BLOCK, L=L)
        return out

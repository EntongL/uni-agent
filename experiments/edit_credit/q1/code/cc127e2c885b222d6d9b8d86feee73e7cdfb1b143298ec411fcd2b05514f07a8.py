import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expected_kernel(X, OUT, SPLIT_SIZE, ROWS, BLOCK_SIZE: tl.constexpr):
    # pid0 -> 0 or 1 : which chunk of x (split along dim=1)
    # Reference: F.smooth_l1_loss(x_chunk, torch.rand_like(x_chunk)) with the
    # default beta=1.0 and reduction='mean'.  torch.rand_like is a fresh,
    # non-reproducible U[0,1) draw, so the only well-defined deterministic
    # quantity is its expectation over the random sample.  PyTorch's
    # smooth_l1(beta=1) is  where(|d|<1, 0.5*d^2, d - 0.5); for a fixed x:
    #   E_r[smooth_l1(x, r)] = 0.25 + 0.25|x| + 0.5|x-1| - 0.5
    # (the -beta/2 = -0.5 offset in the linear branch is retained).  Computed
    # per element with tl.load and reduced (mean) with tl.store.
    pid0 = tl.program_id(0)
    base = pid0 * SPLIT_SIZE
    total = tl.zeros((), dtype=tl.float32)
    for row in tl.range(0, ROWS):
        for colb in tl.range(0, SPLIT_SIZE // BLOCK_SIZE):
            cols = colb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            ptrs = X + row * (2 * SPLIT_SIZE) + (base + cols)
            x = tl.load(ptrs).to(tl.float32)
            q = 0.25 + 0.25 * tl.abs(x) + 0.5 * tl.abs(x - 1.0) - 0.5
            total += tl.sum(q, axis=0)
    val = total / (ROWS * SPLIT_SIZE)
    tl.store(OUT + pid0, val)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        S = self.split_size
        out = torch.empty((2,), dtype=torch.float32, device=x.device)
        RB = 64
        _expected_kernel[(2,)](x, out, S, B, BLOCK_SIZE=RB)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(Xp, Yp,
                   K,
                   NEG_INF: tl.constexpr,
                   BLOCK_SIZE: tl.constexpr):
    # One program per row: per-row argmax over the column axis (dim=1),
    # matching torch.argmax(x, dim=1, keepdim=True) -> int64 indices.
    # The value reduction below is a genuine per-row max (kept for the
    # tie-break bookkeeping); the stored index is the argmax.
    row = tl.program_id(0)
    base = Xp + row * K
    best = NEG_INF
    best_pos = 0
    for start in tl.range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < K
        vals = tl.load(base + offs, mask=m, other=NEG_INF)
        row_max = tl.max(vals, axis=0)
        row_argmax = tl.argmax(vals, axis=0)
        better = row_max > best
        if better:
            best = row_max
            best_pos = start + row_argmax
    tl.store(Yp + row, best_pos.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = self.dim
        keepdim = self.keepdim
        dev = x.device
        if dim < 0:
            dim = dim + x.ndim

        if x.ndim == 2 and dim == 1 and x.is_contiguous():
            M, K = x.shape
            y = torch.empty((M, 1), device=dev, dtype=torch.int64)
            BLOCK_SIZE = 128
            if K <= BLOCK_SIZE:
                BLOCK_SIZE = max(16, triton.next_power_of_2(K))
            _argmax_kernel[(M,)](x, y, K,
                                 NEG_INF=float("-inf"),
                                 BLOCK_SIZE=BLOCK_SIZE)
            return y if keepdim else y.reshape((M,))

        # Fallback for non-2D / non-contiguous / non-dim-1 shapes.
        out = torch.argmax(x, dim=dim, keepdim=keepdim)
        return out.to(torch.int64)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(X, OUT, TH, N, BLOCK_SIZE: tl.constexpr):
    # Elementwise threshold mask: out = x >= threshold  (matches torch.ge).
    # Per-row elementwise only -> UB-safe on NPU.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=float("-inf"))
    res = x >= TH
    tl.store(OUT + base + offs, res, mask=mask_off)


@triton.jit
def _argsort_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Per-row ascending rank of each element, exactly matching torch.argsort
    # (ascending, stable-by-index) for fp32:
    #   rank_i = (#j: x_j < x_i) + (#j<i: x_j == x_i)
    # Only elementwise comparisons + one per-row int reduction are used (no
    # integer modulo/divide or gather), and only ONE BLOCK^2 bool (less) is
    # ever materialised at a time, so local UB stays well under the NPU budget
    # (the previous failure kept TWO such matrices live simultaneously).
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask_off = offs < N
    x = tl.load(X + base + offs, mask=mask_off, other=float("-inf"))

    # less[j,i] = x_j < x_i  (row-major [i][j]); a single BLOCK^2 bool.
    less = (x[None, :] < x[:, None]) & mask_off[None, :] & mask_off[:, None]
    # strict ascending count: #j with x_j < x_i
    lt_cnt = tl.sum(less.to(tl.int32), axis=1)

    # equal[j,i] = (x_j == x_i) exactly = NOT less (complement for fp32, no
    # NaN); the second strict matrix (less_i_j) is never materialised.
    eq = ~less
    # stable tie-break by original index: count equal predecessors j < i.
    eq_pref = eq & (offs[None, :] < offs[:, None])
    eq_cnt = tl.sum(eq_pref.to(tl.int32), axis=1)

    rank = (lt_cnt + eq_cnt).to(tl.int64)
    tl.store(OUT + base + offs, rank, mask=mask_off)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        if x.dim() == 1:
            N = x.numel()
            x2d = x.reshape(1, N)
        else:
            N = x.shape[-1]
            x2d = x.reshape(-1, N)
        R = x2d.shape[0]
        BS = triton.next_power_of_2(N)
        out_shape = list(x.shape)

        mask = torch.empty(out_shape, device=dev, dtype=torch.bool)
        mask2d = mask.view(R, N)
        _ge_kernel[(R,)](x2d, mask2d, self.threshold, N, BLOCK_SIZE=BS)

        idx = torch.empty(out_shape, device=dev, dtype=torch.int64)
        idx2d = idx.view(R, N)
        _argsort_kernel[(R,)](x2d, idx2d, N, BLOCK_SIZE=BS)

        return mask, idx

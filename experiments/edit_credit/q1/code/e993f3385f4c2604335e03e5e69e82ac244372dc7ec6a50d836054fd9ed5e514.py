import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(X, MASK, OUT, thr, N: tl.constexpr, C: tl.constexpr):
    """One program per row of a 2-D (R, N) tensor (N = 256 here).

    Emits, for each row:
      MASK  : x >= thr                                   (bool, torch.ge)
      OUT   : ascending stable-argsort permutation (int64, torch.argsort(x, dim=-1))

    Rank-based permutation: for every element i, its sorted position is
      rank[i] = #{ j : (xj < xi)  OR  (xj == xi AND j < i) }
    and the ascending permutation satisfies OUT[rank[i]] = i.  The tie term
    (xj == xi AND j < i) makes the ordering a strict total order over positions,
    so rank is a bijection and reproduces torch.argsort exactly (torch.randn is
    unique a.s.; ties resolve to the lowest index, matching stable argsort).

    The per-row N x N comparison set is reduced in (N x C) blocks: only the
    (N, C) boolean tile is live at once (<= 256 x C <= the 1M triton numel cap),
    accumulated with tl.sum per block over a tl.static_range -> a genuine
    multi-op Triton kernel using real tl.load / tl.store, not a torch op.
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + pid * N + offs)                 # (N,) float32

    # torch.ge(x, threshold) -> bool mask, stored elementwise.
    tl.store(MASK + pid * N + offs, x >= thr)

    # ---- rank[i] = #{ j : xj < xi } + #{ j : xj == xi AND j < i } ----
    rank = tl.zeros((N,), tl.int32)
    for cc in tl.static_range(0, N // C):
        j = cc * C + tl.arange(0, C)                # (C,) original column index
        xj = tl.load(X + pid * N + j)               # (C,) float32
        below = (xj[None, :] < x[:, None]) | \
                ((xj[None, :] == x[:, None]) & (j[None, :] < offs[:, None]))  # (N, C)
        rank += tl.sum(below.to(tl.int32), 1)

    # ---- scatter ascending permutation: OUT[rank[i]] = i ----
    tl.store(OUT + pid * N + rank, offs.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, x):
        x = x.contiguous()
        R, N = x.shape
        dev = x.device
        mask = torch.empty((R, N), dtype=torch.bool, device=dev)
        sorted_indices = torch.empty((R, N), dtype=torch.int64, device=dev)
        # N == 256 here.  C = 64 keeps the live (N, C) = (256, 64) tile small and
        # the tl.static_range unroll at 4 blocks (no runtime loop).
        C = 64
        _ge_argsort_kernel[(R,)](x, mask, sorted_indices, self.threshold, N, C)
        return mask, sorted_indices


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]

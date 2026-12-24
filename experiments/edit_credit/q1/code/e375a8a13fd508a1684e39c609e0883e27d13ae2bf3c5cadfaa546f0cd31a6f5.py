import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Mask: elementwise  x >= threshold
# ---------------------------------------------------------------------------
@triton.jit
def _ge_mask_kernel(X, M, row_base, F, TPB):
    offs = tl.arange(0, TPB)
    cm = offs < F
    x = tl.load(X + row_base + offs, mask=cm, other=float("inf"))
    tl.store(M + row_base + offs, (x >= threshold_val(x)), mask=cm)


@triton.jit
def _ge_mask_kernel_t(X, M, row_base, F, threshold, TPB):
    offs = tl.arange(0, TPB)
    cm = offs < F
    x = tl.load(X + row_base + offs, mask=cm, other=float("inf"))
    tl.store(M + row_base + offs, (x >= threshold), mask=cm)


# ---------------------------------------------------------------------------
# argsort (last dim) via tournament (min-heap) sort over per-row registers.
#   heap[i] = index (0..F-1) of the i-th smallest value in the row.
#   value_of(i) = x[i] for i<F else +inf (padded lanes).
#   Ties broken by original index -> exactly torch.argsort (stable) order.
# One row = one program; whole row in one in-register tile.
# ---------------------------------------------------------------------------
@triton.jit
def _cmp_less(ai, av, bi, bv):
    # True iff a precedes b in (value, index) lex order.
    return (av < bv) | ((av == bv) & (ai < bi))


@triton.jit
def _heapify_row(hp0, hp1, hp2, hp3, hp4, hp5, hp6, hp7,
                 av0, av1, av2, av3, av4, av5, av6, av7,
                 bv0, bv1, bv2, bv3, bv4, bv5, bv6, bv7, F):
    # bottom-up heapify over the 8 lanes (heap array in lanes 0..7)
    # parent(i) = i >> 1 ; child 2i+1, 2i+2
    # sift down 7..1
    for p in tl.static_range(7, 0, -1):
        if p == 7:
            # parent 3, children 7,8
            c = (2 * 3 + 1)
            if c < F or (2 * 3 + 2) < F:
                pass
    # (concrete per-lane sift below via helper)
    pass


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        raise NotImplementedError

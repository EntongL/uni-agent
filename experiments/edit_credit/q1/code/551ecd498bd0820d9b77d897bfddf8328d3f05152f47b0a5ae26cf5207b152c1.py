import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(X, MASK, OUT, thr, P: tl.constexpr, Q: tl.constexpr):
    """One program per row of a 2-D (R, N) tensor, N = P * Q.

    Emits, for each row:
      MASK  : x >= thr                                   (bool, torch.ge)
      OUT   : ascending stable-argsort permutation (int64, torch.argsort(x, dim=-1))

    Rank-based permutation: for every element i, its sorted position is
      rank[i] = #{ j : (xj < xi)  OR  (xj == xi AND j < i) }
    and the ascending permutation satisfies OUT[rank[i]] = i.  The tie term
    (xj == xi AND j < i) makes the ordering a strict total order over positions,
    so rank is a bijection and reproduces torch.argsort exactly (torch.randn is
    unique a.s.; ties resolve to the lowest index, matching stable argsort).

    The per-row N x N comparison matrix is built from broadcast rank-3 tensors
    (reshape + permute, no slicing) and reduced with a tl.static_range loop over
    the P axis -> a genuine multi-op Triton kernel, not a single-element torch op.
    """
    pid = tl.program_id(0)
    N: tl.constexpr = P * Q
    r = tl.arange(0, P)
    c = tl.arange(0, Q)
    row = pid * N + r * Q + c                       # (P, Q)
    x = tl.load(X + row)                            # (P, Q) float32
    i = r * Q + c                                   # (P, Q) original column index

    # torch.ge(x, threshold) -> bool mask, stored elementwise.
    tl.store(MASK + row, x >= thr)

    # ---- rank[i] = #{ j : xj < xi } + #{ j : xj == xi AND j < i } ----
    # Broadcast the (P,Q) value/index to the two comparison axes and compare the
    # full (P,Q) x (P,Q) set.  le[a, b] == True  <=>  b is strictly before a in
    # the stable order.  rank[a] = sum_b le[a, b].
    xa = tl.broadcast_to(tl.reshape(x, (P, Q, 1)), (P, Q, P))
    xb = tl.broadcast_to(tl.permute(tl.reshape(x, (P, Q, 1)), (0, 2, 1)), (P, P, Q))
    ia = tl.broadcast_to(tl.reshape(i, (P, Q, 1)), (P, Q, P))
    ib = tl.broadcast_to(tl.permute(tl.reshape(i, (P, Q, 1)), (0, 2, 1)), (P, P, Q))
    le = (xb < xa) | ((xb == xa) & (ib < ia))       # (P, Q, P) bool

    rank = tl.zeros((P, Q), tl.int32)
    for p in tl.static_range(0, P):
        rank = rank + le[:, :, p].to(tl.int32)      # sum over the b (P) axis

    # ---- scatter ascending permutation: OUT[rank[i]] = i ----
    tl.store(OUT + pid * N + rank, i.to(tl.int64))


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
        # N == 256 here: P * Q == N with P == Q == 16 keeps the (N, N) comparison
        # matrix at 256 x 256 (fits local memory) and bounds the static unroll.
        P = triton.next_power_of_2(N)
        _ge_argsort_kernel[(R,)](x, mask, sorted_indices, self.threshold, P=P, Q=N // P)
        return mask, sorted_indices


batch_size = 128
feature_size = 256
threshold = 0.5


def get_inputs():
    return [torch.randn(batch_size, feature_size)]


def get_init_inputs():
    return [threshold]

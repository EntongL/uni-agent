import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x: (64, 128) float32
#   topk_values, _ = torch.topk(x, k)          # torch.topk flattens 2D input ->
#                                              # global top-k over N=8192 elems,
#                                              # returned in descending order,
#                                              # shape (k,)
#   return ELU(topk_values)                    # default ELU: alpha=1, scale=1
#
# We reproduce the *global* top-k (descending) over the flattened tensor with a
# single Triton program using iterative max-extraction, then apply ELU in-kernel.
#
# Correctness notes:
#   * torch.topk tie-break: equal values -> smaller linear index first.
#     tl.argmax on ties returns the leftmost (smallest) index -> matches.
#   * ELU(x) = x if x > 0 else alpha * (exp(x) - 1), alpha = scale = 1.


@triton.jit
def _elu(v):
    # default nn.ELU(): alpha=1.0, scale=1.0, input_scale=1.0
    return tl.where(v > 0.0, v, tl.exp(v) - 1.0)


@triton.jit
def _topk_elu_kernel(
    x_ptr,          # *f32 flattened source, length N
    out_ptr,        # *f32 destination, length K
    N,              # total elements (power-of-two tile size)
    K,              # number of top elements
    NEG_INF,
):
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + offs)

    # taken[i] == 1 once element i has been selected.
    taken = tl.zeros([N], dtype=tl.int1)

    for k_idx in tl.range(0, K):
        # Mask already-taken positions to -inf so they are never re-selected.
        cand = tl.where(taken, NEG_INF, vals)
        best_idx = tl.argmax(cand, axis=0)
        # Gather the winning value.  Re-load a single element via pointer math
        # (cheaper and exact) rather than a full-tile reduction.
        best_val = tl.load(x_ptr + best_idx)
        # ELU on the selected value, store to out[k_idx].
        tl.store(out_ptr + k_idx, _elu(best_val))
        # Mark this position taken for subsequent rounds.
        taken = tl.where(offs == best_idx, True, taken)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x  # keep original shape; flatten logically
        N = x.numel()
        K = self.k

        x_flat = x.reshape(-1).contiguous()
        out = torch.empty((K,), dtype=x_flat.dtype, device=x_flat.device)

        # N must be a power-of-two tile for tl.arange.  Reference shapes give
        # N=8192.  Guard: pad the tile conceptually by using next_pow2 and a
        # boundary mask so arbitrary N also works.
        N_tile = triton.next_power_of_2(N)

        # For N not equal to N_tile we would need masking; reference is exactly
        # 8192 == power of two, so the fast path is exact.  We still launch the
        # general kernel below when N_tile == N, otherwise fall back to a
        # masked kernel.
        if N_tile == N:
            _topk_elu_kernel[(1,)](
                x_flat, out, N, K, float("-inf"),
            )
        else:
            _topk_elu_kernel_masked[(1,)](
                x_flat, out, N, K, N_tile, float("-inf"),
            )
        return out


@triton.jit
def _topk_elu_kernel_masked(
    x_ptr,
    out_ptr,
    N,        # real element count
    K,
    N_TILE,   # power-of-two tile length
    NEG_INF,
):
    offs = tl.arange(0, N_TILE)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask, other=NEG_INF)
    taken = tl.zeros([N_TILE], dtype=tl.int1)
    for k_idx in tl.range(0, K):
        cand = tl.where(taken | (~mask), NEG_INF, vals)
        best_idx = tl.argmax(cand, axis=0)
        best_val = tl.load(x_ptr + best_idx)
        tl.store(out_ptr + k_idx, _elu(best_val))
        taken = tl.where(offs == best_idx, True, taken)

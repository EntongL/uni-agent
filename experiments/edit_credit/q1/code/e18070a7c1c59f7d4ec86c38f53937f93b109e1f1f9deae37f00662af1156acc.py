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
# Single Triton program performs global top-k (descending) over the flattened
# tensor via iterative max-extraction, then applies ELU in-kernel.
#   * torch.topk tie-break: equal values -> smaller linear index first.
#     tl.argmax on ties returns the leftmost (smallest) index -> matches.
#   * ELU(x) = x if x > 0 else alpha * (exp(x) - 1), alpha = scale = 1.


@triton.jit
def _elu(v):
    # default nn.ELU(): alpha=1.0, scale=1.0, input_scale=1.0
    return tl.where(v > 0.0, v, tl.exp(v) - 1.0)


@triton.jit
def _topk_elu_kernel(
    x_ptr,        # *f32 flattened source, length N
    out_ptr,      # *f32 destination, length K
    N,            # real element count (runtime)
    K,            # number of top elements (runtime)
    NEG_INF,
    N_TILE: tl.constexpr,   # power-of-two tile length >= N
):
    offs = tl.arange(0, N_TILE)
    inb = offs < N
    vals = tl.load(x_ptr + offs, mask=inb, other=NEG_INF)
    taken = tl.zeros([N_TILE], dtype=tl.int1)

    for k_idx in tl.range(0, K):
        cand = tl.where(taken | (~inb), NEG_INF, vals)
        best_idx = tl.argmax(cand, axis=0)
        best_val = tl.load(x_ptr + best_idx)
        tl.store(out_ptr + k_idx, _elu(best_val))
        taken = tl.where(offs == best_idx, True, taken)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        K = self.k
        x_flat = x.reshape(-1).contiguous()
        out = torch.empty((K,), dtype=x_flat.dtype, device=x_flat.device)
        N_TILE = triton.next_power_of_2(N)
        _topk_elu_kernel[(1,)](
            x_flat, out, N, K, float("-inf"), N_TILE=N_TILE,
        )
        return out

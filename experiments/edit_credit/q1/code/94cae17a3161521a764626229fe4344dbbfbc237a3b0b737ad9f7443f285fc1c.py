import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (verified empirically on torch 2.9):
#   topk_values, _ = torch.topk(x, k)          # no-dim torch.topk == dim=-1
#   return ELU(topk_values)
# For x of shape (R, D): torch.topk(x, k) selects, per row, the top-k values
# along the LAST dimension in descending order -> shape (R, k).  Ties break to
# the smaller column index (tl.argmax returns the leftmost max -> matches).
# ELU default (alpha=1, scale=1): f(v) = v if v>0 else exp(v)-1.
#
# Kernel: one program per row.  Load the row (D values, padded to D_TILE),
# iteratively extract the running maximum K times, ELU each, store out[row,k].


@triton.jit
def _elu(v):
    # default nn.ELU(): alpha=1.0, scale=1.0, input_scale=1.0
    return tl.where(v > 0.0, v, tl.exp(v) - 1.0)


@triton.jit
def _row_topk_elu_kernel(
    x_ptr,        # *f32 source, shape (R, D), row-major contiguous
    out_ptr,      # *f32 destination, shape (R, K), row-major contiguous
    D,            # last-dim size (runtime)
    K,            # top-k count along last dim (runtime), K <= D
    NEG_INF,
    D_TILE: tl.constexpr,   # power-of-two tile length >= D
):
    row = tl.program_id(0)
    offs = tl.arange(0, D_TILE)
    inb = offs < D

    x_row = x_ptr + row * D
    vals = tl.load(x_row + offs, mask=inb, other=NEG_INF)
    taken = tl.zeros([D_TILE], dtype=tl.int1)

    out_row = out_ptr + row * K
    for k_idx in tl.range(0, K):
        cand = tl.where(taken | (~inb), NEG_INF, vals)
        best_idx = tl.argmax(cand, axis=0)
        best_val = tl.load(x_row + best_idx)
        tl.store(out_row + k_idx, _elu(best_val))
        taken = tl.where(offs == best_idx, True, taken)


class ModelNew(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is 2-D (R, D); topk is along the last dim.
        x2 = x.contiguous()
        R = x2.shape[0]
        D = x2.shape[-1]
        K = self.k

        out = torch.empty((R, K), dtype=x2.dtype, device=x2.device)
        D_TILE = triton.next_power_of_2(D)

        _row_topk_elu_kernel[(R,)](
            x2, out, D, K, float("-inf"), D_TILE=D_TILE,
        )
        return out

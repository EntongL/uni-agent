import torch
import torch.nn as nn
import triton
import triton.language as tl


# Row-wise fused Softmax -> argmax(dim=1) -> one_hot(num_classes).
# One program handles one row of length C (num_classes). C is padded to a
# power-of-two block via masking. tl.max/tl.min are Triton reductions over the
# row vector; the earliest-max tie-break matches torch.argmax (first index).
@triton.jit
def _softmax_argmax_onehot_kernel(
    xp,             # *fp32, shape [B, C]
    op,             # *i64, shape [B, C]
    RB, RC,         # runtime dims (row count, cols)
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < RC

    # masked lanes carry -inf so reductions always reflect a real element.
    xv = tl.load(xp + row * RC + offs_c, mask=mask, other=float("-inf"))

    # ---- softmax over the row (dim=1) ----
    mrow = tl.max(xv, 0)                 # running max for numerical stability
    ex = tl.exp(xv - mrow)
    ex = tl.where(mask, ex, 0.0)
    srow = tl.sum(ex, 0)
    sm = ex / srow                       # softmax row

    # ---- argmax over the row of the softmax (== argmax of x) ----
    sm_m = tl.where(mask, sm, float("-inf"))
    peak = tl.max(sm_m, 0)
    eq = (sm_m == peak) & mask
    # losers get an offset strictly larger than any real offset so they never
    # win the reduction; winners keep their own column offset.
    cand = tl.where(eq, offs_c, RC + BLOCK_C)
    amx = tl.min(cand, 0)                # earliest winning column offset

    # ---- one_hot: op[row, amx] = 1, else 0 ----
    oh = (offs_c == amx).to(tl.int64)
    oh = tl.where(mask, oh, 0)
    tl.store(op + row * RC + offs_c, oh, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dim = int(dim)

    def forward(self, x):
        x = x.contiguous()
        C = self.num_classes
        B = int(x.shape[0])
        row_len = int(x.shape[1])
        assert row_len == C, f"expected row length {C}, got {row_len}"

        out = torch.empty((B, C), device=x.device, dtype=torch.int64)

        # BLOCK_C = smallest power-of-two >= C (C >= 1 always here).
        blk = 1
        while blk < C:
            blk *= 2
        _softmax_argmax_onehot_kernel[(B,)](x, out, B, C, blk)
        return out

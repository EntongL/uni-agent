import torch
import torch.nn as nn
import triton
import triton.language as tl


# Row-wise fused Softmax -> class-selection -> one_hot(num_classes).
# One program handles one full row of length C (num_classes); the tail of the
# power-of-two vector is masked out. The selected column is recovered by the
# first occurrence of the largest softmax mass, mirroring torch row argmax.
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

    # masked lanes carry -inf so the row reductions always see a real element.
    xv = tl.load(xp + row * RC + offs_c, mask=mask, other=float("-inf"))

    # ---- softmax over the row (dim=1), numerically stabilized ----
    mrow = tl.max(xv, 0)
    ex = tl.exp(xv - mrow)
    ex = tl.where(mask, ex, 0.0)
    srow = tl.sum(ex, 0)
    sm = ex / srow                       # normalized softmax row

    # ---- pick the winning column: first index holding the top mass ----
    sm_m = tl.where(mask, sm, float("-inf"))
    peak = tl.max(sm_m, 0)
    eq = (sm_m == peak) & mask
    # losers receive an offset beyond any real column so they cannot win the
    # reduce-to-smallest; winners keep their own column offset.
    cand = tl.where(eq, offs_c, RC + BLOCK_C)
    amx = tl.min(cand, 0)                # earliest column attaining the peak

    # ---- one_hot: op[row, amx] = 1, all other columns 0 ----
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

        # block width = smallest power-of-two not below C (triton helper, C>=1)
        blk = int(triton.next_power_of_2(int(C)))
        _softmax_argmax_onehot_kernel[(B,)](x, out, B, C, blk)
        return out

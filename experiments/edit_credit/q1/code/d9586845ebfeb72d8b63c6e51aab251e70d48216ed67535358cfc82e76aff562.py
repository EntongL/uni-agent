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
    x_ptr,          # *fp32, shape [B, C]
    out_ptr,        # *i64, shape [B, C]
    B, C,           # runtime dims
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C

    # masked lanes carry -inf so reductions always reflect a real element.
    x = tl.load(x_ptr + row * C + offs_c, mask=mask, other=float("-inf"))

    # ---- softmax over the row (dim=1) ----
    mrow = tl.max(x, 0)                 # running max for numerical stability
    ex = tl.exp(x - mrow)
    ex = tl.where(mask, ex, 0.0)
    srow = tl.sum(ex, 0)
    sm = ex / srow                      # softmax row

    # ---- argmax over the row of the softmax (== argmax of x) ----
    sm_m = tl.where(mask, sm, float("-inf"))
    peak = tl.max(sm_m, 0)
    eq = (sm_m == peak) & mask
    # candidate indices: valid equal-lanes keep their offset, losers get a
    # value strictly larger than any real offset so they never win the reduce.
    idx_cand = tl.where(eq, offs_c, C + BLOCK_C)
    argmax = tl.min(idx_cand, 0)        # earliest winning offset

    # ---- one_hot: out[row, argmax] = 1, else 0 ----
    onehot = (offs_c == argmax).to(tl.int64)
    onehot = tl.where(mask, onehot, 0)
    tl.store(out_ptr + row * C + offs_c, onehot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dim = int(dim)

    def forward(self, x):
        x = x.contiguous()
        C = self.num_classes
        B = int(x.shape[0])
        # softmax(dim=1) then argmax(dim=1); every row has length C == num_classes
        row_len = int(x.shape[1])
        assert row_len == C, f"expected row length {C}, got {row_len}"

        out = torch.empty((B, C), device=x.device, dtype=torch.int64)

        # BLOCK_C is the smallest power-of-two >= C (C >= 1 always here).
        blk = 1
        while blk < C:
            blk *= 2
        grid = (B,)
        _softmax_argmax_onehot_kernel[grid](x2=x, out_ptr=out, B=B, C=C, BLOCK_C=blk)
        return out

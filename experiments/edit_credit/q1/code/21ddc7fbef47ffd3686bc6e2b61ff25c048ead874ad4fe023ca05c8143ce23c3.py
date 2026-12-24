import torch
import torch.nn as nn
import triton
import triton.language as tl


# Row-wise fused Softmax -> argmax(dim=1) -> one_hot(num_classes).
# One program handles one row of length C (num_classes). C is padded to a
# multiple of the chosen block via masking. num_classes here is small (10)
# but we keep BLOCK_C a compile-time power-of-two >= C and mask the tail.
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

    x = tl.load(x_ptr + row * C + offs_c, mask=mask, other=float("-inf"))

    # ---- softmax over the row (dim=1) ----
    m = tl.max(x, 0)
    # guard the fully-masked (impossible) case; keep finite
    m = tl.where(tl.isfinite(m), m, 0.0)
    ex = tl.exp(x - m)
    ex = tl.where(mask, ex, 0.0)
    s = tl.sum(ex, 0)
    s = tl.where(s > 0, s, 1.0)
    sm = ex / s  # softmax row

    # ---- argmax over the row of the softmax (== argmax of x) ----
    # Use masked values so padded lanes never win.
    sm_m = tl.where(mask, sm, float("-inf"))
    amax = tl.max(sm_m, 0)
    # earliest index achieving the max (matches torch.argmax tie-break = first)
    eq = (sm_m == amax) & mask
    idx_eq = tl.where(eq, offs_c, C)          # C is beyond valid range
    argmax = tl.min(idx_eq, 0)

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
        B = x.shape[0] if x.dim() == 2 else 1
        x2 = x.view(B, -1) if x.dim() != 2 else x
        # reference softmax dim=1 then argmax(dim=1); input row length == C
        row_len = x2.shape[1]
        assert row_len == C, f"expected row length {C}, got {row_len}"

        out = torch.empty((B, C), device=x.device, dtype=torch.int64)

        BLOCK_C = triton.next_power_of_2(max(C, 1))
        # num_classes is small; launch one program per row.
        grid = (B,)
        _softmax_argmax_onehot_kernel[grid](x2, out, B, C, BLOCK_C=BLOCK_C)
        return out

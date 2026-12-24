import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_onehot_kernel(
    X,   # pointer to (B, C, H, W) contiguous fp32
    OUT, # pointer to (B, C, H, W) contiguous fp32 (one-hot)
    B,   # batch (int)
    C,   # num classes (int)
    HW,  # H * W (int)
    nprog,  # number of programs on axis 0 (int)
    BLOCK: tl.constexpr,  # tile width for the one-hot row store (power of two)
):
    pid = tl.program_id(0)
    # Fixed grid of programs; each program strides through (b, hw) rows.
    for row in tl.range(pid, B * HW, nprog):
        b = row // HW
        hw = row % HW
        base = b * (C * HW) + hw  # X[b, c, hw] == X[base + c*HW]

        # Argmax over channels of tanh(x).  tanh is strictly increasing, so the
        # winning channel equals argmax over x; apply tanh to mirror nn.Tanh on
        # the reduced values.  The strict '>' keeps the FIRST (smallest c)
        # occurrence of the max, matching torch.argmax exactly.  This loop is
        # independent of C (no magic-number bound on any vector register).
        best_val = float("-inf")
        best_c = 0
        for c in tl.range(0, C):
            v = tl.math.tanh(tl.load(X + base + c * HW))
            if v > best_val:
                best_val = v
                best_c = c

        # Write the one-hot row OUT[b, :, hw] strictly within [0, C).  The tile
        # loop below is C-bounded, so the (c2 == best_c) predicate can only be
        # true at the genuine argmax slot and is never true at channel 0 when
        # best_c != 0.  The scalar guard additionally skips the store if best_c
        # somehow fell outside [0, C) (defensive; normally always in range).
        if best_c < C:
            rowoff = b * (C * HW) + hw
            offs = tl.arange(0, BLOCK)
            for start in tl.range(0, C, BLOCK):
                c2 = start + offs
                cmask = c2 < C
                tl.store(OUT + rowoff + c2 * HW,
                         (c2 == best_c).to(tl.float32), mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        out = torch.empty((B, C, H, W), dtype=torch.float32, device=x.device)
        GRID = 256  # fixed grid; each program loops tiles via num_programs(0)
        BLOCK = 16  # power of two tile width reused across the whole row (C)
        _tanh_onehot_kernel[(GRID,)](x, out, B, C, HW, GRID, BLOCK=BLOCK)
        return out

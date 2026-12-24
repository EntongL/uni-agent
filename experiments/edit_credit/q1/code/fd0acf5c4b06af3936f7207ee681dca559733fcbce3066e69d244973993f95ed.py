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
    GRID,   # fixed grid size (int)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    # Linear row index over (B, HW) pairs: each row is one (b, hw) location.
    # Fixed grid of programs; each program strides through the rows.
    for row in tl.range(pid, B * HW, nprog):
        b = row // HW
        hw = row % HW
        base = b * (C * HW) + hw  # X[b, c, hw] == X[base + c*HW]

        # Argmax over channels of tanh(x).  tanh is strictly increasing, so the
        # winning channel is identical to argmax over x; apply tanh to mirror
        # nn.Tanh on the reduced values.  tl.argmax picks the FIRST (smallest
        # channel) occurrence of the max, matching torch.argmax exactly.
        c = tl.arange(0, BLOCK)
        cmask = c < C
        vals = tl.load(X + base + c * HW, mask=cmask, other=float("-inf"))
        vals = tl.math.tanh(vals)
        best_c = tl.argmax(vals, axis=0)

        # Write the one-hot row OUT[b, :, hw] directly.
        rowoff = b * (C * HW) + hw
        c2 = tl.arange(0, BLOCK)
        cmask2 = c2 < C
        tl.store(OUT + rowoff + c2 * HW, (c2 == best_c).to(tl.float32), mask=cmask2)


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
        BLOCK = 32  # power of two >= C (num_classes=10)
        _tanh_onehot_kernel[(GRID,)](x, out, B, C, HW, GRID, BLOCK=BLOCK)
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_over_channels_kernel(
    X,  # pointer to (B, C, H, W)
    IDX,  # pointer to (B, HW) int32 winning channel index
    C,  # num classes (int)
    HW,  # H * W (int)
):
    pid = tl.program_id(0)
    # pid = b * HW + hw
    b = pid // HW
    hw = pid % HW

    # torch.argmax semantics: the first (smallest c) occurrence of the maximum
    # value.  tanh is strictly increasing so the argmax channel over tanh(x)
    # equals that over x; apply tanh to mirror nn.Tanh on the reduced values.
    best_val = float("-inf")
    best_idx = 0
    for c in range(0, C):
        v = tl.math.tanh(tl.load(X + b * (C * HW) + c * HW + hw))
        if v > best_val or (v == best_val and c < best_idx):
            best_val = v
            best_idx = c
    tl.store(IDX + pid, best_idx)


@triton.jit
def _onehot_broadcast_kernel(
    X,  # pointer to (B, C, H, W)
    IDX,  # pointer to (B, HW) int32
    OUT,  # pointer to (B, C, H, W)
    B,  # batch (int)
    C,  # num classes (int)
    HW,  # H * W (int)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = B * C * HW
    nprog = tl.num_programs(0)
    for start in tl.range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        c = (offs // HW) % C
        hw = offs % HW
        b = offs // (C * HW)
        argmax = tl.load(IDX + b * HW + hw, mask=mask, other=0)
        val = (c == argmax).to(tl.float32)
        tl.store(OUT + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        idx = torch.empty((B, HW), dtype=torch.int32, device=x.device)
        out = torch.empty((B, C, HW), dtype=torch.float32, device=x.device)
        _argmax_over_channels_kernel[(B * HW,)](x, idx, C, HW)
        _onehot_broadcast_kernel[(256,)](x, idx, out, B, C, HW, BLOCK=256)
        return out.reshape(B, C, H, W)

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_one_hot_kernel(
    X,  # pointer to (B, C, H, W)
    OUT,  # pointer to (B, C) output one-hot
    HW,  # H * W (int)
    C,  # num classes (int)
):
    row = tl.program_id(0)
    base = X + row * (C * HW)

    # argmax over the whole (C*HW) flattened region for this row, using the
    # first-occurrence-wins semantics of torch.argmax.  tanh is strictly
    # increasing, so argmax over tanh(x) == argmax over x; apply tanh anyway
    # to mirror nn.Tanh.  Scalar loop keeps tie-breaking exact and cheap here
    # (C*HW is small, e.g. 10*28*28 = 7840).
    best_val = float("-inf")
    best_idx = 0
    for i in range(0, C * HW):
        v = tl.load(base + i)
        v = tl.math.tanh(v)
        if v > best_val:
            best_val = v
            best_idx = i

    channel = best_idx // HW
    for c in range(0, C):
        val = (c == channel).to(tl.int64)
        tl.store(OUT + row * C + c, val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C), dtype=torch.int64, device=x.device)
        HW = H * W
        _tanh_argmax_one_hot_kernel[(B,)](x, out, HW, C)
        return out

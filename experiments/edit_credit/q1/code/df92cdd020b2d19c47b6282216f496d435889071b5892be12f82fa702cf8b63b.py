import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_argmax_onehot_kernel(X, Y,
                                num_classes, spatial,
                                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)

    x_base = X + pid * num_classes * spatial
    y_base = Y + pid * num_classes * spatial

    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = 0

    for c in range(num_classes):
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < spatial
        x = tl.load(x_base + c * spatial + offs, mask=mask, other=float("-inf")).to(tl.float32)
        # tanh via exp2 (stable, avoids fp32 pow precision issues)
        e = tl.exp2(x * 2.0 * 1.4426950408889634)
        t = (e - 1.0) / (e + 1.0)
        cmax = tl.max(t, 0)
        if cmax > best_val:
            best_val = cmax
            best_idx = c

    # zero the whole (num_classes * spatial) block
    total = num_classes * spatial
    for b in range(0, total, BLOCK_SIZE):
        offs = b + tl.arange(0, BLOCK_SIZE)
        tl.store(y_base + offs, tl.zeros((BLOCK_SIZE,), dtype=tl.int64), mask=offs < total)

    # set the winning class index to 1
    tl.store(y_base + best_idx, tl.full((), 1, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        spatial = H * W
        out = torch.empty((B, self.num_classes, H, W), device=x.device, dtype=torch.int64)
        BLOCK_SIZE = 128
        while BLOCK_SIZE < spatial:
            BLOCK_SIZE *= 2
        _tanh_argmax_onehot_kernel[(B,)](x, out, C, spatial, BLOCK_SIZE=BLOCK_SIZE)
        return out

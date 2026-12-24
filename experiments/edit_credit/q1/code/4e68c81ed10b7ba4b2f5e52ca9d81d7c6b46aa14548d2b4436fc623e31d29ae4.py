import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(X, OUT,
                         C, H, W,
                         THRESHOLD,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    HW = H * W
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    # combined key: value * HW + index.  Maximizing this key yields the
    # maximum value, and on ties the smallest index (first occurrence),
    # matching torch.argmax.
    best_key = tl.full((), float("-inf"), tl.float32)
    for c in range(C):
        base = X + (pid * C + c) * HW
        x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)
        x = tl.minimum(x, THRESHOLD)
        key = x * HW + offs.to(tl.float32)
        key = tl.where(mask, key, float("-inf"))
        best_key = tl.maximum(best_key, tl.max(key))
    best_idx = tl.floor(best_key / HW).to(tl.int64)
    tl.store(OUT + pid, best_idx)


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.num_channels = num_channels
        self.relu6_threshold = float(relu6_threshold)

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _relu6_argmax_kernel[(B,)](
            x, out, C, H, W, self.relu6_threshold,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

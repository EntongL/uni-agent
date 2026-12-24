import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(X, Out, HW, THRESHOLD, BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = b * 3 * HW
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    c0 = tl.load(X + base + 0 * HW + offs, mask=mask, other=0)
    c1 = tl.load(X + base + 1 * HW + offs, mask=mask, other=0)
    c2 = tl.load(X + base + 2 * HW + offs, mask=mask, other=0)
    # Apply ReLU6: clamp to [0, THRESHOLD]
    c0 = tl.minimum(tl.maximum(c0, 0), THRESHOLD)
    c1 = tl.minimum(tl.maximum(c1, 0), THRESHOLD)
    c2 = tl.minimum(tl.maximum(c2, 0), THRESHOLD)
    # argmax with first-max-wins tie-breaking
    # result = 0 if c0 >= c1 and c0 >= c2
    # result = 1 if c1 > c0 and c1 >= c2
    # result = 2 if c2 > c0 and c2 > c1
    result = tl.zeros([BLOCK_HW], dtype=tl.int64)
    result = tl.where((c1 > c0) & (c1 >= c2), 1, 0)
    result = tl.where((c2 > c0) & (c2 > c1), 2, result)
    tl.store(Out + b * HW + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.relu6_threshold = relu6_threshold

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty(B, H, W, dtype=torch.int64, device=x.device)
        HW = H * W
        BLOCK_HW = triton.next_power_of_2(HW)
        _relu6_argmax_kernel[(B,)](x, out, HW, self.relu6_threshold, BLOCK_HW=BLOCK_HW)
        return out

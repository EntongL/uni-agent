import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_argmax_kernel(X, Out,
                         C, H, W,
                         threshold,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    B = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    base = B * C * H * W + h * W + w
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    # x[b, c, h, w] = base + c * H * W
    ptrs = X + base + offs * (H * W)
    x = tl.load(ptrs, mask=mask, other=float('-inf'))

    # ReLU6: clamp(x, 0, threshold)
    x = tl.maximum(x, 0.0)
    x = tl.minimum(x, threshold)

    # argmax over channels (dim=1); ties -> smallest index
    best_val = tl.max(x, axis=0)
    eq = (x == best_val) & mask
    best_idx = tl.min(tl.where(eq, offs, BLOCK_SIZE), axis=0)

    tl.store(Out + pid, best_idx)


class ModelNew(nn.Module):
    def __init__(self, num_channels, relu6_threshold):
        super().__init__()
        self.num_channels = num_channels
        self.relu6_threshold = relu6_threshold

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(C)
        grid = (B * H * W,)
        _relu6_argmax_kernel[grid](
            x, out, C, H, W, self.relu6_threshold,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

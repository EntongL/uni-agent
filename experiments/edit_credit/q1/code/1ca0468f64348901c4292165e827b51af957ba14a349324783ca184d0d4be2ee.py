import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rot90_gt_kernel(X, Out, D0, H, W, threshold, BLOCK: tl.constexpr):
    # X, Out viewed as contiguous rank-3 (D0, H, W).  90deg rotation of the
    # (H, W) plane in the opposite (CW) sense: out[r, c] = x[c, W-1-r].
    i = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    m = off < H * W
    r = off // W
    c = off % W
    sr = c
    sc = W - 1 - r
    src_off = i * H * W + sr * W + sc
    v = tl.load(X + src_off, mask=m)
    b = (v > threshold)
    dst_off = i * H * W + r * W + c
    tl.store(Out + dst_off, b, mask=m)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        H, W = x.shape[-2], x.shape[-1]
        outer = x.numel() // (H * W)
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        D0 = outer
        BLOCK = triton.next_power_of_2(H * W)
        _rot90_gt_kernel[(D0,)](x, out, D0, H, W, threshold, BLOCK=BLOCK)
        return out

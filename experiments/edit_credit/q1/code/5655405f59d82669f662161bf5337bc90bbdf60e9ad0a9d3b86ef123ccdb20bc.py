import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan2num_kernel(X, Out, C, H, W):
    idx = tl.program_id(0)
    b = idx // (C * H * W)
    rem = idx % (C * H * W)
    c = rem // (H * W)
    hw = rem % (H * W)

    # sum over channels (dim=1), keepdim -> value is channel-independent
    acc = 0.0
    for cc in range(C):
        x = tl.load(X + b * C * H * W + cc * H * W + hw)
        acc += x

    # nan_to_num: nan -> 0, +inf -> +max, -inf -> -max
    fmax = 3.4028234663852886e38
    finite = acc * acc != fmax
    acc = tl.where((acc > 0) & (finite == 0), fmax, acc)
    acc = tl.where((acc < 0) & (finite == 0), -fmax, acc)
    acc = tl.where(finite == 1, acc, 0.0)

    tl.store(Out + idx, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B * C * H * W, device=x.device, dtype=x.dtype)
        _sum_nan2num_kernel[(B * C * H * W,)](
            x, out, C, H, W,
        )
        return out.view(-1)

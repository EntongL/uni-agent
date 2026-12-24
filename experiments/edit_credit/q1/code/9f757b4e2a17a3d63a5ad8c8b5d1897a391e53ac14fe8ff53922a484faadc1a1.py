import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_split_kernel(X, Y1, Y2, S1, S2,
                           BLOCK_C: tl.constexpr):
    # One program per row. Softplus the row and scatter into two contiguous
    # buffers Y1 ([R, S1]) and Y2 ([R, S2]) so the dim=1 split is materialised
    # inside the kernel.
    r = tl.program_id(0)
    C = S1 + S2
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    x = tl.load(X + r * C + c, mask=mask)
    # softplus: log1p(exp(x)) for x <= threshold, x for x > threshold
    out = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    m1 = mask & (c < S1)
    tl.store(Y1 + r * S1 + c, out, mask=m1)
    m2 = mask & (c >= S1)
    tl.store(Y2 + r * S2 + (c - S1), out, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.softplus = nn.Softplus()
        self.split_sizes = split_sizes
        self.n_classes = n_classes

    def forward(self, x):
        R, C = x.shape
        s1, s2 = self.split_sizes
        y1 = torch.empty((R, s1), dtype=x.dtype, device=x.device)
        y2 = torch.empty((R, s2), dtype=x.dtype, device=x.device)
        BLOCK_C = 1
        while BLOCK_C < C:
            BLOCK_C *= 2
        grid = (R,)
        _softplus_split_kernel[grid](
            x, y1, y2, s1, s2,
            BLOCK_C=BLOCK_C,
        )
        return y1, y2

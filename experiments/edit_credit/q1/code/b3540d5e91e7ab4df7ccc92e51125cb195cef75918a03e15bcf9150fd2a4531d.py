import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_split_kernel(X, Y1, Y2, N, S1, S2,
                           R1, C1, R2, C2,
                           BLOCK: tl.constexpr):
    # Softplus the whole [R, C] tensor and scatter the result into two
    # contiguous buffers Y1 ([R, S1]) and Y2 ([R, S2]) so the split along
    # dim=1 is materialised inside the kernel.
    pid = tl.program_id(0)
    np = tl.num_programs(0)
    C = S1 + S2
    for start in range(pid * BLOCK, N, np * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        r = offs // C
        c = offs % C
        x = tl.load(X + offs, mask=mask)
        # softplus: log1p(exp(x)) for x <= threshold, x for x > threshold
        out = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        m1 = mask & (c < S1)
        tl.store(Y1 + r * C1 + c, out, mask=m1)
        m2 = mask & (c >= S1)
        tl.store(Y2 + r * C2 + (c - S1), out, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.softplus = nn.Softplus()
        self.split_sizes = split_sizes
        self.n_classes = n_classes

    def forward(self, x):
        R, C = x.shape
        s1, s2 = self.split_sizes
        N = R * C
        y1 = torch.empty((R, s1), dtype=x.dtype, device=x.device)
        y2 = torch.empty((R, s2), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _softplus_split_kernel[grid](
            x, y1, y2, N, s1, s2,
            R, s1, R, s2,
            BLOCK=BLOCK,
        )
        return y1, y2

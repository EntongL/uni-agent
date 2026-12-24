import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(X, Y, min_val, max_val,
                            SPLIT_SIZE, NUM_SPLITS,
                            ROWSTRIDE, N,
                            CH,
                            BLK_C: tl.constexpr, BLK_N: tl.constexpr):
    pc = tl.program_id(0)
    pn = tl.program_id(1)

    offs_c = pc * BLK_C + tl.arange(0, BLK_C)
    offs_n = pn * BLK_N + tl.arange(0, BLK_N)
    cmask = offs_c < CH
    nmask = offs_n < N

    # per-channel block index and intra-block position
    b = offs_c // SPLIT_SIZE
    c = offs_c % SPLIT_SIZE
    s = tl.minimum(b, NUM_SPLITS - 1)
    ic = s * SPLIT_SIZE + c            # input channel (same tensor layout)
    oc = (s + 1) * SPLIT_SIZE - c      # output channel

    ncol = tl.arange(0, BLK_N)[None, :]
    xb = ic[:, None] * ROWSTRIDE + ncol
    yb = oc[:, None] * ROWSTRIDE + ncol

    mask2d = cmask[:, None] & nmask[None, :]
    xv = tl.load(X + xb, mask=mask2d, other=0.0)
    xv = tl.minimum(tl.maximum(xv, min_val), max_val)
    tl.store(Y + yb, xv, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        split_size = self.split_size
        in_channels = x.shape[self.input_size]
        num_splits = (in_channels + split_size - 1) // split_size

        y = torch.empty_like(x)

        BLK_C = triton.next_power_of_2(in_channels)
        if BLK_C > 256:
            BLK_C = 256
        BLK_N = 1024

        if ndim > 1:
            # element count after the channel dim, e.g. H*W (or H*W*...)
            trailing = 1
            for i in range(self.input_size + 1, ndim):
                trailing *= x.shape[i]
            ROWSTRIDE = trailing
            N = trailing
        else:
            ROWSTRIDE = 1
            N = 1

        grid = (triton.cdiv(in_channels, BLK_C), triton.cdiv(N, BLK_N))
        _split_clamp_cat_kernel[grid](
            x, y, self.min_value, self.max_value,
            split_size, num_splits,
            ROWSTRIDE, N,
            in_channels,
            BLK_C=BLK_C, BLK_N=BLK_N,
        )
        return y

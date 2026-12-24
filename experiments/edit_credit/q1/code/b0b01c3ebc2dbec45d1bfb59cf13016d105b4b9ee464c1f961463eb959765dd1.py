import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(X, Y, min_val, max_val,
                            SPLIT_SIZE, NUM_SPLITS,
                            CH, N,
                            BLK_C: tl.constexpr, BLK_N: tl.constexpr):
    pn = tl.program_id(1)

    offs_c = tl.arange(0, BLK_C)
    offs_n = pn * BLK_N + tl.arange(0, BLK_N)
    cmask = offs_c < CH
    nmask = offs_n < N

    b = offs_c // SPLIT_SIZE
    c = offs_c % SPLIT_SIZE
    s = tl.minimum(b, NUM_SPLITS - 1)
    ic = s * SPLIT_SIZE + c
    oc = (s + 1) * SPLIT_SIZE - c

    row = offs_c[:, None] * N + offs_n[None, :]
    mask2d = cmask[:, None] & nmask[None, :]
    xv = tl.load(X + row, mask=mask2d, other=0.0)
    xv = tl.minimum(tl.maximum(xv, min_val), max_val)
    tl.store(Y + row, xv, mask=mask2d)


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

        if ndim > 1:
            trailing = 1
            for i in range(self.input_size + 1, ndim):
                trailing *= x.shape[i]
            N = trailing
        else:
            N = 1

        BLK_C = min(256, triton.next_power_of_2(in_channels))
        BLK_N = min(16, triton.next_power_of_2(N))

        grid = (1, triton.cdiv(N, BLK_N))
        _split_clamp_cat_kernel[grid](
            x, y, self.min_value, self.max_value,
            split_size, num_splits,
            in_channels, N,
            BLK_C=BLK_C, BLK_N=BLK_N,
        )
        return y

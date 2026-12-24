import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(X, Y, min_val, max_val,
                            SPLIT_SIZE, NUM_SPLITS,
                            N, ROWS_PER_PROG,
                            BLK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLK_N)

    for r in range(pid * ROWS_PER_PROG, (pid + 1) * ROWS_PER_PROG):
        s = r // N
        n = r % N
        b = s // SPLIT_SIZE
        c = s % SPLIT_SIZE
        blk = tl.minimum(b, NUM_SPLITS - 1)
        ic = blk * SPLIT_SIZE + c
        oc = (blk + 1) * SPLIT_SIZE - c
        xb = X + ic * N + n
        yb = Y + oc * N + n
        for i in range(0, N, BLK_N):
            m = (i + offs) < N
            xv = tl.load(xb + (i + offs), mask=m, other=0.0)
            xv = tl.minimum(tl.maximum(xv, min_val), max_val)
            tl.store(yb + (i + offs), xv, mask=m)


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

        BLK_N = 1024
        if ndim > 1:
            trailing = 1
            for i in range(self.input_size + 1, ndim):
                trailing *= x.shape[i]
            N = trailing
        else:
            N = 1

        total_rows = in_channels * N
        ROWS_PER_PROG = (total_rows + 255) // 256
        _split_clamp_cat_kernel[(256,)](
            x, y, self.min_value, self.max_value,
            split_size, num_splits,
            N, ROWS_PER_PROG,
            BLK_N=BLK_N,
        )
        return y

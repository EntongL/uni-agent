import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X_ptr, OUT_ptr,
                    N,  # number of columns (inner dim)
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    # mask for columns
    mask = offs < N
    # loop over tiles if N > BLOCK_SIZE
    acc = tl.zeros([BLOCK_SIZE], dtype=X_ptr.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_SIZE):
        cur = start + offs
        cur_mask = cur < N
        vals = tl.load(base + cur, mask=cur_mask, other=0.)
        acc += vals
    # reduce over the block
    res = tl.sum(acc, axis=0)
    tl.store(OUT_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x_2d = x.view(x.size(0), -1)
        M, N = x_2d.shape
        out = torch.empty((M,), device=x_2d.device, dtype=x_2d.dtype)
        # choose block size as power of 2 >= N, capped
        BLOCK_SIZE = triton.next_power_of_2(N)
        # cap to avoid huge blocks
        if BLOCK_SIZE > 1024:
            BLOCK_SIZE = 1024
        _row_sum_kernel[(M,)](x_2d, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

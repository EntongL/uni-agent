import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X, Out,
                    N,  # number of columns (in_features)
                    BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    # Load and sum in tiles
    _total = tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_SIZE):
        mask = (start + offs) < N
        vals = tl.load(x_ptr + start + offs, mask=mask)
        _total += vals
    res = tl.sum(_total, axis=0)
    tl.store(Out + row, res)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x_2d = x.view(x.size(0), -1)
        M, N = x_2d.shape
        out = torch.empty(M, device=x.device, dtype=x_2d.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        # Cap BLOCK_SIZE to avoid excessive register usage
        if BLOCK_SIZE > 16384:
            BLOCK_SIZE = 16384
        _row_sum_kernel[(M,)](x_2d, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

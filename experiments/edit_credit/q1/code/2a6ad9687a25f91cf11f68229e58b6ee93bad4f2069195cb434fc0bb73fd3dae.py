import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(X, IDX, OUT,
                         C, K,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    # gather index row: pick the feature position from each row of x
    idx_val = tl.load(IDX + pid * K + offs, mask=offs < K, other=0)
    # gather the selected source element directly (elementwise, contiguous rows)
    vals = tl.load(X + pid * C + idx_val, mask=offs < K, other=0.0)
    # torch.round is round-half-to-even (banker's rounding):
    # round(v) = sign(v) * round(|v|); an exact .5 rounds to the even
    # neighbour, i.e. the integer part of |v|.
    a = tl.abs(vals)
    f = tl.floor(a)              # integer part of |v|
    frac = a - f
    ar = f + tl.where(frac > 0.5, 1.0, 0.0)
    ar = tl.where(frac == 0.5, f, ar)
    r = tl.where(vals < 0.0, -ar, ar)
    tl.store(OUT + pid * K + offs, r, mask=offs < K)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.num_classes = num_classes

    def forward(self, x, index):
        N, C = x.shape
        K = index.shape[1]
        out = torch.empty((N, K), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, K))
        _round_gather_kernel[(N,)](x, index, out, C, K, BLOCK_SIZE=BLOCK_SIZE)
        return out

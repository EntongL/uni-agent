import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_gather_kernel(X, IDX, OUT,
                         N, C, K,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    idx_val = tl.load(IDX + pid * K + offs, mask=offs < K, other=0)
    src = X + pid * C + idx_val
    vals = tl.load(src, mask=offs < K, other=0.0)
    # torch.round is round-half-to-even (banker's rounding)
    r = tl.floor(vals + 0.5)
    rem = tl.abs(vals - tl.floor(vals))
    r = tl.where((rem == 0.5) & ((tl.to(r, tl.int32) & 1) == 0), r - 1.0, r)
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
        BLOCK_SIZE = triton.next_power_of_2(K)
        _round_gather_kernel[(N,)](x, index, out, N, C, K, BLOCK_SIZE=BLOCK_SIZE)
        return out

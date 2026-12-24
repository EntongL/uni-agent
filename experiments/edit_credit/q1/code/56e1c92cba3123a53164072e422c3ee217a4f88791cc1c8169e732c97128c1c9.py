import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_gather_flip_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    x_row = tl.load(x_ptr + row * N + cols)

    # Compute ascending rank by chunking the comparison dimension to reduce UB pressure
    rank = tl.zeros([BLOCK_N], dtype=tl.int32)
    for start in tl.range(0, BLOCK_N, CHUNK):
        ccols = start + tl.arange(0, CHUNK)
        x_c = tl.load(x_ptr + row * N + ccols)  # (CHUNK,)
        # x_row[:, None] vs x_c[None, :] -> (BLOCK_N, CHUNK)
        less_c = (x_c[None, :] < x_row[:, None]).to(tl.int32)
        eq_c = ((x_c[None, :] == x_row[:, None]) & (ccols[None, :] < cols[:, None])).to(tl.int32)
        rank += tl.sum(less_c + eq_c, axis=1)

    # Flipped: ascending rank r maps to output position N-1-r
    out_pos = (N - 1) - rank

    tl.store(out_ptr + row * N + out_pos, x_row)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super(ModelNew, self).__init__()
        self.dimension = dimension

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        _argsort_gather_flip_kernel[(M,)](x, out, N, BLOCK_N=N, CHUNK=32)
        return out

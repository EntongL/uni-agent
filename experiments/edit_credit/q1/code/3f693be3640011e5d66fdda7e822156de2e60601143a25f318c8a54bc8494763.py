import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row_kernel(XROW, OUTROW, N: tl.constexpr):
    # One program per row (N columns).  Ascending rank of each element within its
    # row (ties broken by ascending column index, stable / insertion order), then
    # mapped to the element's row-major flat position so that the per-row ascending
    # rank (which is constant down each column) lands in the correct row-major slot.
    # rank[r] = #{ c : x[c] < x[r] } + #{ c < r : x[c] == x[r] }
    # computed exactly in 64-bit int (N=128 -> rank < 128, exact in fp32).
    offs = tl.arange(0, N)
    x = tl.load(XROW + offs)
    lt = (x[:, None] < x[None, :]).to(tl.int64)   # LT[r,c] = 1 if x[c] < x[r]
    le = (x[:, None] <= x[None, :]).to(tl.int64)  # LE[r,c] = 1 if x[c] <= x[r]
    eq = le - lt                                  # EQ[r,c] = 1 if x[c] == x[r]
    cm = (offs[None, :] < offs[:, None]).to(tl.int64)  # c < r
    less = tl.sum(lt, 1)                          # per r: #{ c : x[c] < x[r] }
    eq_before = tl.sum(eq * cm, 1)                # per r: #{ c < r : x[c] == x[r] }
    rank = less + eq_before                       # stable ascending rank, 0..N-1
    pos = rank + (tl.program_id(0).to(tl.int64) * N)
    posf = pos.to(tl.float32)                     # integer < 2^23 -> exact
    tl.store(OUTROW + offs, tl.sin(posf))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        N = int(x.shape[-1])
        n_rows = 1
        for d in shape[:-1]:
            n_rows = n_rows * d
        out = torch.empty(shape, dtype=torch.float32, device=x.device)
        _argsort_sin_row_kernel[(n_rows,)](
            x, out, N,
            BLOCK_SIZE=N,
        )
        return out

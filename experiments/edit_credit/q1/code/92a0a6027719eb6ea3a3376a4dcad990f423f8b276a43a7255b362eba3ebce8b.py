import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row(
    X,
    Out,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Stable ascending argsort of one row of length N (N==BLOCK_SIZE),
    then elementwise sin of the sorted index (int64 -> fp32)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    v = tl.load(X + row * N + offs)
    # Stable sort: on ties the lower index comes first.
    vkey = v.to(tl.float64) * (1.0 - 1e-12) - offs.to(tl.float64) * 1e-12

    # ---- online insertion sort of (vkey, idx) into buffers ----
    c = tl.zeros((), tl.int32) + 1
    bval = tl.full((BLOCK_SIZE,), 0.0, tl.float64)
    bidx = tl.zeros((BLOCK_SIZE,), tl.int32)

    for _ in range(BLOCK_SIZE):
        # active mask for the first c slots
        am = offs < c
        # insert key at position j: j = number of existing elements <= key
        j = tl.sum(tl.where(am, (bval <= vkey).to(tl.int32), 0), 0)
        # shift slots [j, c-1] right by one (vectorised over offs)
        src = tl.where((offs >= j) & (offs < (c - 1)), offs + 1, offs)
        newval = tl.load(bval + src, mask=am, other=0.0)
        newidx = tl.load(bidx + src, mask=am, other=0)
        newval = tl.where(offs == j, vkey, newval)
        newidx = tl.where(offs == j, offs, newidx)
        bval = newval
        bidx = newidx
        c += 1

    idx64 = bidx.to(tl.int64)
    out = tl.sin(idx64.to(tl.float32))
    tl.store(Out + row * N + offs, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        # x is 2D (M, N); argsort along dim=self.input_size == 1
        M, N = x.shape
        out = torch.empty_like(x)
        _argsort_sin_row[(M,)](x, out, N, BLOCK_SIZE=N)
        return out

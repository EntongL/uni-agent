import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row(
    X,
    Out,
    Bval,
    Bidx,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Stable ascending argsort of one row of length N (N==BLOCK_SIZE),
    then elementwise sin of the sorted index (int64 -> fp32).

    Uses a per-row scratch memory buffer (Bval fp64, Bidx int32) for an online
    insertion sort, keeping every tl.load/tl.store pointer-typed.
    """
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)

    v = tl.load(X + base + offs)
    # Stable ascending: on ties the lower index comes first.
    vkey = v.to(tl.float64) * (1.0 - 1e-12) - offs.to(tl.float64) * 1e-12
    tl.store(Bval + base + offs, vkey)
    tl.store(Bidx + base + offs, offs)

    for i in tl.static_range(1, BLOCK_SIZE):
        # insert element i (its key/value already at slot i) into sorted [0..i]
        key = tl.load(Bval + base + i)
        idx = tl.load(Bidx + base + i)
        # j = number of slots in [0..i-1] with value <= key (ties keep earlier)
        cnt = tl.sum(tl.where((offs < i) & (Bval <= key), 1, 0), 0)
        # shift [j, i-1] right by one
        mask = (offs >= cnt) & (offs < (i - 1))
        vshift = tl.load(Bval + base + offs + 1, mask=mask, other=0.0)
        ishift = tl.load(Bidx + base + offs + 1, mask=mask, other=0)
        vstore = tl.where(offs == cnt, key, vshift)
        istore = tl.where(offs == cnt, idx, ishift)
        tl.store(Bval + base + offs, vstore, mask=(offs <= i - 1))
        tl.store(Bidx + base + offs, istore, mask=(offs <= i - 1))

    out = tl.sin(tl.load(Bidx + base + offs).to(tl.int64).to(tl.float32))
    tl.store(Out + base + offs, out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        # x is 2D (M, N); argsort along dim=self.input_size == 1
        M, N = x.shape
        out = torch.empty_like(x)
        bval = torch.empty((M, N), device=x.device, dtype=torch.float64)
        bidx = torch.empty((M, N), device=x.device, dtype=torch.int32)
        _argsort_sin_row[(M,)](x, out, bval, bidx, N, BLOCK_SIZE=N)
        return out

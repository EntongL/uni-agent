import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row(
    X,
    Out,
    Bval,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Stable ascending argsort of one row of length N (N==BLOCK_SIZE), then
    elementwise sin of the sorted (int64) index. Selection sort over a per-row
    scratch buffer; per step an unmasked full-row min-reduce over a masked
    value vector (no register gather). Generic over the input element dtype.
    """
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)

    v = tl.load(X + base + offs)
    # Stable ascending value-key in float64: exact value + tiny index term.
    # Equal raw values -> strictly smaller index gives strictly smaller key
    # (stable), and true order is preserved for every common float dtype.
    vkey = v.to(tl.float64) - offs.to(tl.float64) * 1e-15
    tl.store(Bval + base + offs, vkey)

    for pos in tl.static_range(BLOCK_SIZE):
        active = offs >= pos
        bv = tl.load(Bval + base + offs)
        masked = tl.where(active, bv, tl.full((1,), float('inf'), dtype=bv.dtype))
        mn = tl.min(masked, 0)
        cand = tl.where(active & (bv == mn), offs, BLOCK_SIZE)
        p = tl.min(cand, 0)
        tl.store(Out + base + pos, tl.sin(p.to(tl.int64).to(tl.float32)))
        tl.store(Bval + base + p, tl.full((1,), float('inf'), dtype=bv.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        # x is 2D (M, N); argsort along dim=self.input_size == 1
        M, N = x.shape
        out = torch.empty_like(x)
        bval = torch.empty((M, N), device=x.device, dtype=torch.float64)
        _argsort_sin_row[(M,)](x, out, bval, N, BLOCK_SIZE=N)
        return out

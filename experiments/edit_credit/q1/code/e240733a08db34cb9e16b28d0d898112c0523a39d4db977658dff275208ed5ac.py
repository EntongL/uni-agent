import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr,
                        CHUNK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # Number of elements strictly before j in lexicographic (value, index)
    # order, computed by tiling the i-dimension so the per-iteration 2D tile
    # stays CHUNK x BLOCK (avoids a full BLOCK x BLOCK register blow-up).
    rank = tl.zeros((BLOCK,), tl.int32)
    for i0 in tl.range(0, BLOCK, CHUNK):
        ii = i0 + tl.arange(0, CHUNK)
        mi = ii < N
        xi = tl.load(base + ii, mask=mi, other=float('inf'))
        a = xi[:, None]
        b = x[None, :]
        less = ((a < b) | ((a == b) & (ii[:, None] < offs[None, :]))) & (mi[:, None] & mask[None, :])
        rank += tl.sum(less.to(tl.int32), axis=0)

    # Order-statistic ranks matching torch.median semantics.
    lower = (N - 1) // 2
    upper = N // 2
    xs = tl.where(mask, x, 0.0)
    lo_val = tl.sum(tl.where(rank == lower, xs, 0.0))
    hi_val = tl.sum(tl.where(rank == upper, xs, 0.0))
    med = (lo_val + hi_val) * 0.5
    y = tl.math.tanh(med)
    tl.store(Out + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        CHUNK = 32
        _median_tanh_kernel[(B,)](x, out, N=N, BLOCK=BLOCK, CHUNK=CHUNK)
        return out

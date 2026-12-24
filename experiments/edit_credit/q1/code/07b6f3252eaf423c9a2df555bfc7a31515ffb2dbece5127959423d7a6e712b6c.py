import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    row_base = X + r * N
    vals = tl.load(row_base + offs, mask=mask, other=float("-inf"))
    idxs = tl.where(mask, offs.to(tl.float32), float("-inf"))
    ranks = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for c in tl.static_range(BLOCK_SIZE):
        co = tl.full((BLOCK_SIZE,), c, tl.int32).to(tl.float32)
        cv = tl.where(co < N, vals, float("-inf"))
        ci = tl.where(co < N, co, float("-inf"))
        ranks += (cv < vals).to(tl.float32)
        eq = (cv == vals).to(tl.float32)
        ranks += tl.where((ci < idxs) & (eq == 1.0), 1.0, 0.0)
    out = tl.sin(ranks.to(tl.float64)).to(OUT.dtype.element_ty)
    tl.store(OUT + r * N + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            N = x.shape[0]
            out = torch.empty_like(x)
            BLOCK = triton.next_power_of_2(N)
            _argsort_sin_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK)
            return out
        base, N = x.shape[0], x.shape[-1]
        xf = x.reshape(base, N)
        out = torch.empty_like(x)
        of = out.reshape(base, N)
        BLOCK = triton.next_power_of_2(N)
        _argsort_sin_kernel[(base,)](xf, of, N, BLOCK_SIZE=BLOCK)
        return out

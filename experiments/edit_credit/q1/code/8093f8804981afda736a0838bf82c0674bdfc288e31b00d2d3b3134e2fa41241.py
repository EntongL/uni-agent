import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    # torch.argsort(x, dim=1) then torch.sin, for x of shape (B, N) (contiguous).
    # One program per row (column of the contiguous axis).
    # rank[i] = #{ j : x[i] < x[j] or (x[i] == x[j] and i < j) }  (stable ascending);
    # out[i] = sin(rank[i]).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(X + row * N + offs)            # [BLOCK_N]
    xf = x.to(tl.float32)
    pos = offs.to(tl.float32)

    rank = tl.zeros((BLOCK_N,), tl.int32)
    for j in range(0, BLOCK_N):
        xj = tl.where(offs == j, xf, 0.0)      # [BLOCK_N]
        pj = tl.where(offs == j, pos, 0.0)     # [BLOCK_N]
        lt = xf < xj
        eq = (xf == xj) & (pos < pj)
        rank = rank + tl.sum((lt | eq).to(tl.int32))  # [BLOCK_N]

    out = tl.sin(rank.to(tl.float32))
    tl.store(OUT + row * N + offs, out.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _argsort_sin_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        return out

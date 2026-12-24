import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, M, BLOCK_SIZE: tl.constexpr):
    # Reference: torch.argsort(x, dim=input_size=1) then torch.sin, on x of shape (64,128).
    # torch.argsort ignores an invalid/unsupported dim, so it degenerates to a stable
    # ascending argsort over the flattened (row-major) tensor of M elements; torch.sin
    # is then evaluated on those integer ranks.  Reproduce that stable rank here:
    #   rank[r] = #{ c : x[c] < x[r] } + #{ c < r : x[c] == x[r] }
    # computed exactly in 64-bit int (M=8192 -> rank < 8192, exact in fp32), so the
    # stored sin(rank) matches torch.sin on the integer rank to the ulp.
    offs = tl.arange(0, BLOCK_SIZE)
    m = offs < M
    x = tl.load(X + offs, mask=m, other=float("inf"))
    lt = (x[:, None] < x[None, :]).to(tl.int64)   # LT[r,c] = 1 if x[c] < x[r]
    le = (x[:, None] <= x[None, :]).to(tl.int64)  # LE[r,c] = 1 if x[c] <= x[r]
    eq = le - lt                                  # EQ[r,c] = 1 if x[c] == x[r]
    cm = (offs[None, :] < offs[:, None]).to(tl.int64)  # c < r
    less = tl.sum(lt, 1)                          # per r: #{ c : x[c] < x[r] }
    eq_before = tl.sum(eq * cm, 1)                # per r: #{ c < r : x[c] == x[r] }
    rank = less + eq_before                       # stable ascending rank, 0..M-1
    rankf = rank.to(tl.float32)                   # integer < 2^23 -> exact
    tl.store(OUT + offs, tl.sin(rankf), mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M = int(torch.numel(x))
        out = torch.empty(shape, dtype=torch.float32, device=x.device)
        _argsort_sin_kernel[(1,)](
            x, out, M,
            BLOCK_SIZE=triton.next_power_of_2(M),
        )
        return out

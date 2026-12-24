import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(Xp, Op, ROWS, N: tl.constexpr):
    row = tl.program_id(0)
    base = Xp + row * N
    x = tl.load(base + tl.arange(0, N))

    ii = tl.arange(0, N)[:, None]  # [N,1] index of element i
    jj = tl.arange(0, N)[None, :]  # [1,N] index of element j

    # value at index i, value at index j
    Vi = tl.load(base + ii)  # [N,1]
    Vj = tl.load(base + jj)  # [1,N]

    less = (Vj < Vi)            # v_j < v_i
    eq = (Vj == Vi)
    tie = eq & (jj < ii)        # stable: equal value, smaller index first
    cnt = (less | tie).to(tl.int32)
    rank = tl.sum(cnt, axis=1)  # [N] rank of element i

    # scatter: out[rank_i] = i
    pos = tl.arange(0, N)[None, :]   # [1,N]
    match = (pos == rank[:, None]).to(tl.float32)  # [N,N]
    idx_val = tl.sum(match * ii.to(tl.float32), axis=0)  # [N] index value at each position

    res = tl.sin(idx_val)
    tl.store(Op + row * N + tl.arange(0, N), res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x, dtype=torch.float32)
        _argsort_sin_kernel[(rows,)](x, out, rows, N=N)
        return out

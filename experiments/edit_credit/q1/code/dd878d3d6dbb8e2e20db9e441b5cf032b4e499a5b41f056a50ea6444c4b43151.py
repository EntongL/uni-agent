import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(Xp, Op, N: tl.constexpr, CH: tl.constexpr):
    row = tl.program_id(0)
    base = Xp + row * N

    ii = tl.arange(0, N)[:, None]  # [N,1] index of element i
    Vi = tl.load(base + ii)        # [N,1] value of element i

    # rank_i = number of j with (v_j < v_i) or (v_j == v_i and j < i)
    rank = tl.zeros((N,), dtype=tl.int32)
    for c in tl.static_range(0, N, CH):
        jj = c + tl.arange(0, CH)[None, :]  # [1,CH]
        Vj = tl.load(base + jj)             # [1,CH]
        less = (Vj < Vi)                     # [N,CH]
        eq = (Vj == Vi)
        tie = eq & (jj < ii)                 # stable ascending
        cnt = (less | tie).to(tl.int32)
        rank += tl.sum(cnt, axis=1)          # [N]

    # invert permutation: res[p] = i such that rank_i == p
    pos = tl.arange(0, N)[None, :]           # [1,N]
    res = tl.zeros((N,), dtype=tl.float32)
    for c in tl.static_range(0, N, CH):
        ic = c + tl.arange(0, CH)            # [CH] element i values
        rk_i = tl.sum((tl.arange(0, N)[None, :] == ic[:, None]) * rank[None, :], axis=1)  # [CH] rank of each i in chunk
        match = (pos == rk_i[:, None]).to(tl.float32)  # [CH,N]
        res += tl.sum(match * ic.to(tl.float32)[:, None], axis=0)  # [N]

    out = tl.sin(res)
    tl.store(Op + row * N + tl.arange(0, N), out)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        rows = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x, dtype=torch.float32)
        _argsort_sin_kernel[(rows,)](x, out, N=N, CH=16)
        return out

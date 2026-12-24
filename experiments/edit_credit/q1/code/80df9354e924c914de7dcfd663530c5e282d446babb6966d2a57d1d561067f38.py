import torch
import triton
import triton.language as tl


@triton.jit
def _sort_gather_add_kernel(x_ptr, out_ptr, addend_ptr, N, NB: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, NB)
    kmask = k < N
    base = row * N
    # inf-padded for rank ordering (invalid i must rank to N so RM==0)
    vals = tl.load(x_ptr + base + k, mask=kmask, other=float('inf'))
    # 0-padded safe copy for the scatter multiply (avoid inf*0 -> NaN)
    sv = tl.where(kmask, vals, 0.0)

    ii = tl.arange(0, NB)[:, None]
    kk = tl.arange(0, NB)[None, :]
    vi = vals[:, None]   # (NB,1) element i
    vk = vals[None, :]   # (1,NB) element k
    valid_k = (kk < N)
    less = (vk < vi) & valid_k          # (NB,NB)
    eq_klti = (vk == vi) & (kk < ii) & valid_k
    M = (less | eq_klti).to(vals.dtype)
    rank = tl.sum(M, 1)                 # (NB,) rank of element i

    jj = tl.arange(0, NB)[None, :]      # (1,NB) j
    rankc = rank[:, None]               # (NB,1)
    RM = (rankc == jj)                  # (NB,NB) [i,j]
    outv = tl.sum(sv[:, None] * RM.to(sv.dtype), 0)  # (NB,) over i -> out[j]
    outv = outv + tl.load(addend_ptr)
    tl.store(out_ptr + base + k, outv, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = vector_size
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        x = x.contiguous()
        N = int(x.shape[-1])
        out = torch.empty_like(x)
        shape = x.shape
        rows = 1
        for d in shape[:-1]:
            rows *= d
        rows = max(int(rows), 1)
        NB = max(triton.next_power_of_2(N), 2)
        _sort_gather_add_kernel[(rows,)](x, out, self.addend, N, NB)
        return out

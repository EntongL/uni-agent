import torch
import torch.nn
import triton
import triton.language as tl


_EPS = 1e-8


@triton.jit
def _cosself_index_select_kernel(X, IDX, OUT, R, C, K, SEL, eps, BLOCK_INNER: tl.constexpr):
    # Fused: index_select(x, SEL, IDX) then cosine_similarity(T, T, dim=1).
    # x is contiguous 2D (R, C). SEL in {0,1} selects the index_select dim.
    #   SEL==1: T[i, k] = x[i, IDX[k]]   (T shape (R, K)); out[i] reduces over k in [0, K). grid=R.
    #   SEL==0: T[k, j] = x[IDX[k], j]   (T shape (K, C)); out[k] reduces over j in [0, C). grid=K.
    # cosine self-similarity line: ss=sum(v*v); res = ss / clamp_min(sqrt(ss)*sqrt(ss), eps).
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_INNER)
    if SEL == 1:
        i = pid
        m_in = offs < K
        idx = tl.load(IDX + offs, mask=m_in, other=0)
        ptrs = X + i * C + idx
        vals = tl.load(ptrs, mask=m_in, other=0.0)
    else:
        krow = pid
        m_in = offs < C
        row = tl.load(IDX + krow)
        ptrs = X + row * C + offs
        vals = tl.load(ptrs, mask=m_in, other=0.0)
    vv = vals * vals
    ss = tl.sum(vv, 0)
    n = tl.sqrt(ss)
    denom = n * n
    denom = tl.maximum(denom, eps)
    res = ss / denom
    if SEL == 1:
        tl.store(OUT + pid, res)
    else:
        tl.store(OUT + pid, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        idx = self.index
        sel = int(self.dim) % 2
        xc = x.contiguous()
        R = xc.shape[0]
        C = xc.shape[1]
        K = int(idx.shape[0])
        if sel == 1:
            grid_outer = R
            inner_len = K
            out = torch.empty((R,), device=xc.device, dtype=xc.dtype)
        else:
            grid_outer = K
            inner_len = C
            out = torch.empty((K,), device=xc.device, dtype=xc.dtype)
        block_inner = triton.next_power_of_2(int(inner_len))
        _cosself_index_select_kernel[(grid_outer,)](
            xc, idx, out, R, C, K, sel, _EPS, BLOCK_INNER=block_inner
        )
        return out

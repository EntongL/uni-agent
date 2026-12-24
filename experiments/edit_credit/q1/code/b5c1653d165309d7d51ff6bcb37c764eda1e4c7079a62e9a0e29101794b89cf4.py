import torch
import triton
import triton.language as tl


# Unified single kernel for index_select + cosine_similarity(self, dim=1).
#
# Reference:  indexed = torch.index_select(x, dim, index);  F.cosine_similarity(indexed, indexed)
# cosine_similarity(v, v, dim=1)[o] = sum_j v[o,j]^2 / (||v[o]|| * ||v[o]||)  (== 1 for nonzero rows)
#
# x is 2-D (R, C).  Two layouts, selected by MODE (runtime int):
#   MODE == 1 (dim==1): out has length R.  row r reduces over k in [0,K): v = x[r, index[k]]
#   MODE == 0 (dim==0): out has length K.  row k reduces over c in [0,C): v = x[index[k], c]
@triton.jit
def _cos_self_kernel(Xp, Idx, Op,
                     R, C, K, MODE,
                     s_r, s_c,
                     BLK_C: tl.constexpr):
    o = tl.program_id(0)

    if MODE == 1:
        # gather K scalars along columns of row o
        base = Xp + o.to(tl.int64) * s_r
        acc = tl.zeros((), dtype=tl.float32)
        for k0 in tl.range(0, K, 1):
            col = tl.load(Idx + k0).to(tl.int64)
            v = tl.load(base + col * s_c).to(tl.float32)
            acc += v * v
        dn = acc
    else:
        # gather one full row index[k] vectorized over C
        src_r = tl.load(Idx + o).to(tl.int64)
        base = Xp + src_r * s_r
        cc = tl.arange(0, BLK_C)
        cmask = cc < C
        vv = tl.load(base + cc * s_c, mask=cmask, other=0.0).to(tl.float32)
        dn = tl.sum(tl.where(cmask, vv * vv, 0.0))

    denom = tl.sqrt(dn) * tl.sqrt(dn)
    denom = tl.where(denom == 0.0, 1e-12, denom)
    res = (dn / denom).to(Op.dtype.element_ty)
    tl.store(Op + o, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super(ModelNew, self).__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        idx = self.index.contiguous()
        R, C = x.shape
        K = idx.shape[0]
        dev = x.device

        if self.dim == 1:
            L = R
            mode = 1
        else:
            L = K
            mode = 0
        out = torch.empty((L,), device=dev, dtype=x.dtype)

        if mode == 1:
            BLK_C = 16
        else:
            BLK_C = 16
            n = C
            while BLK_C < n:
                BLK_C = BLK_C * 2

        _cos_self_kernel[(L,)](x, idx, out, R, C, K, mode,
                               x.stride(0), x.stride(1), BLK_C=BLK_C)
        return out

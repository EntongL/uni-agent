import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# dim == 1 : x is (R, C). indexed[r, k] = x[r, index[k]], shape (R, K).
# cosine_similarity(indexed, indexed, dim=1) -> out[r]
#   = sum_k x[r,index[k]]^2 / ( sqrt(sum_k ..) * sqrt(sum_k ..) )
# ---------------------------------------------------------------------------
@triton.jit
def _kern_dim1(Xp, Idx, Op, R, C, K,
               s_r, s_c):
    r = tl.program_id(0)
    base = Xp + r * s_r
    dot_num = tl.zeros((), dtype=Xp.dtype.element_ty)
    for k0 in tl.range(0, K, 1):
        idx = tl.load(Idx + k0)
        c = idx.to(tl.int64)
        v = tl.load(base + c * s_c)
        dot_num += v * v
    dn = dot_num.to(tl.float32)
    denom = tl.sqrt(dn) * tl.sqrt(dn)
    denom = tl.where(denom == 0.0, 1e-12, denom)
    out = (dn / denom).to(Op.dtype.element_ty)
    tl.store(Op + r, out)


# ---------------------------------------------------------------------------
# dim == 0 : x is (R, C). indexed[k, c] = x[index[k], c], shape (K, C).
# cosine_similarity(indexed, indexed, dim=1) -> out[k]
# ---------------------------------------------------------------------------
@triton.jit
def _kern_dim0(Xp, Idx, Op, R, C, K,
               s_r, s_c,
               BLK_C: tl.constexpr):
    k = tl.program_id(0)
    src_r = tl.load(Idx + k).to(tl.int64)
    base = Xp + src_r * s_r
    cc = tl.arange(0, BLK_C)
    cmask = cc < C
    v = tl.load(base + cc * s_c, mask=cmask, other=0.0).to(tl.float32)
    v2 = tl.where(cmask, v * v, 0.0)
    dn = tl.sum(v2)
    denom = tl.sqrt(dn) * tl.sqrt(dn)
    denom = tl.where(denom == 0.0, 1e-12, denom)
    out = (dn / denom).to(Op.dtype.element_ty)
    tl.store(Op + k, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super(ModelNew, self).__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        idx = self.index.contiguous()
        K = idx.shape[0]
        dev = x.device

        if self.dim == 1:
            R, C = x.shape
            out = torch.empty((R,), device=dev, dtype=x.dtype)
            _kern_dim1[(R,)](x, idx, out, R, C, K, x.stride(0), x.stride(1))
        else:
            R, C = x.shape
            out = torch.empty((K,), device=dev, dtype=x.dtype)
            BLK_C = triton.next_power_of_2(max(1, C))
            _kern_dim0[(K,)](x, idx, out, R, C, K, x.stride(0), x.stride(1), BLK_C=BLK_C)
        return out

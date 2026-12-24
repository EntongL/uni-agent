import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, Out, r, c, k, RSTRIDE, CSTRIDE, KSTRIDE,
                      TOTAL_C, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    C = TOTAL_C
    row = pid // C
    col = pid % C
    kk = tl.arange(0, BLOCK_K)
    kmask = kk < k
    base_off = row * RSTRIDE + col * CSTRIDE + kk * KSTRIDE
    fv = tl.load(X + base_off, mask=kmask, other=1.0).to(tl.float32)
    p = tl.prod(fv, 0)
    val = tl.where(col >= row, p, 0.0)
    tl.store(Out + row * C + col, val.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 1:
            x = x.unsqueeze(0)
        S = x.shape
        if ndim == 3:
            d0, d1, d2 = S[0], S[1], S[2]
            dim = int(self.dim)
            if dim == 0:
                r, c, k = d1, d2, d0
                rs, cs, ks = d1 * d2, d2, 1
            elif dim == 1:
                r, c, k = d0, d2, d1
                rs, cs, ks = d1 * d2, d2, 1
            else:
                r, c, k = d0, d1, d2
                rs, cs, ks = d1 * d2, d2, 1
        else:
            r, c, k = S[0], S[1], 1
            rs, cs, ks = S[1], 1, 0
        out = torch.empty((r, c), dtype=x.dtype, device=x.device)
        BLOCK_K = max(1, triton.next_power_of_2(k))
        _prod_tril_kernel[(r * c,)](x, out, r, c, k, rs, cs, ks, c, BLOCK_K=BLOCK_K)
        return out


def get_inputs():
    return [torch.randn(3, 4, 5)]


def get_init_inputs():
    return [2]

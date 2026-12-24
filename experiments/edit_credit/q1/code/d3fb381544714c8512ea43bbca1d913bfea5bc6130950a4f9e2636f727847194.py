import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, Out, R, C, K, RSTRIDE, CSTRIDE, KSTRIDE,
                      ROWS_PER_PROG: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    offs_r = pid_r * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, K)
    cmask = offs_c < C
    rmask = offs_r < R
    base = offs_r[:, None] * RSTRIDE + offs_c[None, :] * CSTRIDE + offs_k[None, None] * KSTRIDE
    mask = (cmask[None, :] & rmask[:, None]).to(tl.int1)
    x = tl.load(X + base, mask=mask, other=1.0).to(tl.float32)
    acc = tl.prod(x, axis=2)
    acc = tl.where(offs_c[None, :] >= offs_r[:, None], acc, 0.0)
    omask = (cmask[None, :] & rmask[:, None]).to(tl.int1)
    tl.store(Out + offs_r[:, None] * C + offs_c[None, :], acc.to(Out.dtype.element_ty), mask=omask)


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
        BLOCK_C = max(16, triton.next_power_of_2(c))
        ROWS_PER_PROG = 1
        grid = (triton.cdiv(r, ROWS_PER_PROG),)
        _prod_tril_kernel[grid](x, out, r, c, k, rs, cs, ks,
                                ROWS_PER_PROG=ROWS_PER_PROG, BLOCK_C=BLOCK_C)
        return out


def get_inputs():
    return [torch.randn(3, 4, 5)]


def get_init_inputs():
    return [2]

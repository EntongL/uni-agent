import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(
    x_ptr,
    out_ptr,
    N, C,
    inv_denom,
    inv_N,
    BM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    c0 = pid * BLOCK_N
    cc = c0 + tl.arange(0, BLOCK_N)
    cmask = cc < C
    rr = tl.arange(0, BM)
    rmask = rr < N
    m2 = rmask[:, None] & cmask[None, :]

    base = x_ptr + cc[None, :] + rr[:, None] * C
    v = tl.load(base, mask=m2, other=0.0).to(tl.float32)
    S1 = tl.sum(v, 0)
    S2 = tl.sum(v * v, 0)
    S1 = tl.where(cmask, S1, 0.0)
    S2 = tl.where(cmask, S2, 0.0)
    ss = S2 - S1 * S1 * inv_N
    var = ss * inv_denom
    fac = tl.sqrt(tl.maximum(var, 0.0))
    o = v / fac[None, :]
    obase = out_ptr + cc[None, :] + rr[:, None] * C
    tl.store(obase, o.to(out_ptr.dtype.element_ty), mask=m2)


def _cap_pow2(v, cap):
    # clamp a power-of-two tile size up to cap using a plain conditional
    return cap if v > cap else v


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        N, C = x.shape
        out = torch.empty_like(x)
        BLOCK_N = _cap_pow2(triton.next_power_of_2(C), 256)
        BM = triton.next_power_of_2(N)
        denom = (N - 1) if self.unbiased else N
        inv_denom = 1.0 / float(denom)
        inv_N = 1.0 / float(N)
        grid = (triton.cdiv(C, BLOCK_N),)
        _std_div_kernel[grid](
            x, out, N, C,
            inv_denom, inv_N,
            BM=BM, BLOCK_N=BLOCK_N,
        )
        return out

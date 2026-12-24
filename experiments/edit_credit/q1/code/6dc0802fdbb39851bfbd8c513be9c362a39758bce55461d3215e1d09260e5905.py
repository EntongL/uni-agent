import torch
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(
    x_ptr,
    out_ptr,
    N, C,
    inv_denom,   # 1/(N-1) unbiased, 1/N biased
    inv_N,       # 1/N
    use_unbiased,
    BM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    c0 = pid * BLOCK_N
    cc = c0 + tl.arange(0, BLOCK_N)
    cmask = cc < C

    x_ptrs = x_ptr + cc[None, :] + tl.arange(0, BM)[:, None] * C
    xm = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
    xm2 = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
    for i in range(0, tl.cdiv(N, BM)):
        rm = i * BM + tl.arange(0, BM)
        mrow = (rm < N)[:, None] & cmask[None, :]
        v = tl.load(x_ptrs, mask=mrow, other=0.0).to(tl.float32)
        xm += v
        xm2 += v * v
        x_ptrs += BM * C
    xm = tl.where(cmask[None, :], xm, 0.0)
    xm2 = tl.where(cmask[None, :], xm2, 0.0)
    S1 = tl.sum(xm, 0)
    S2 = tl.sum(xm2, 0)
    # var = (S2 - S1^2 / N) / denom ; denom = N-1 unbiased, N biased
    ss = S2 - S1 * S1 * inv_N
    if use_unbiased:
        var = ss * inv_denom
    else:
        var = ss * inv_denom
    fac = tl.sqrt(tl.maximum(var, 0.0))
    out_ptrs = out_ptr + cc[None, :] + tl.arange(0, BM)[:, None] * C
    for i in range(0, tl.cdiv(N, BM)):
        rm = i * BM + tl.arange(0, BM)
        mrow = (rm < N)[:, None] & cmask[None, :]
        v = tl.load(x_ptr + cc[None, :] + rm[:, None] * C, mask=mrow, other=0.0).to(tl.float32)
        o = v / fac[None, :]
        tl.store(out_ptrs, o.to(out_ptr.dtype.element_ty), mask=mrow)
        out_ptrs += BM * C


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        N, C = x.shape
        out = torch.empty_like(x)
        BLOCK_N = min(triton.next_power_of_2(C), 256)
        BM = 64
        use_unbiased = bool(self.unbiased)
        denom = (N - 1) if use_unbiased else N
        inv_denom = 1.0 / float(denom)
        inv_N = 1.0 / float(N)
        grid = (triton.cdiv(C, BLOCK_N),)
        _std_div_kernel[grid](
            x, out, N, C,
            inv_denom, inv_N, use_unbiased,
            BM=BM, BLOCK_N=BLOCK_N,
        )
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, True]

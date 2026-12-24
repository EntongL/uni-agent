import torch
import triton
import triton.language as tl


# Kernel: for each column j, reduce over the dim-0 axis (length M) of a 2D tensor
# of shape (M, K). Compute variance with the requested unbiased flag,
# std = sqrt(var), then out[m, j] = x[m, j] / std[j].
#
# Each program owns one column j. It loops over M in tiles to accumulate
# sum(x) and sum(x^2) in float64 for stability, computes mean and variance
# analytically, then divides.
@triton.jit
def _std_div_kernel(
    x_ptr,
    out_ptr,
    M,          # length of reduction axis (dim 0)
    K,          # number of columns (dim 1)
    n_unbiased, # correction factor: N/(N-1) if unbiased else 1.0
    M_TILE: tl.constexpr,
):
    j = tl.program_id(0)  # column index in [0, K)

    offs_m = tl.arange(0, M_TILE)

    s1 = tl.zeros((M_TILE,), dtype=tl.float64)
    s2 = tl.zeros((M_TILE,), dtype=tl.float64)

    for start in tl.range(0, M, M_TILE):
        m_idx = start + offs_m
        m_mask = m_idx < M
        ptrs = x_ptr + m_idx * K + j
        val = tl.load(ptrs, mask=m_mask, other=0.0)
        v64 = val.to(tl.float64)
        s1 += v64
        s2 += v64 * v64

    sum1 = tl.sum(s1)
    sum2 = tl.sum(s2)

    Mf = M.to(tl.float64)
    mean = sum1 / Mf
    var_pop = (sum2 - sum1 * sum1 / Mf) / Mf
    var_pop = tl.maximum(var_pop, 0.0)
    var = var_pop * n_unbiased
    std = tl.sqrt(var)

    std_out = std.to(out_ptr.dtype.element_ty)

    for start in tl.range(0, M, M_TILE):
        m_idx = start + offs_m
        m_mask = m_idx < M
        ptrs = x_ptr + m_idx * K + j
        val = tl.load(ptrs, mask=m_mask, other=0.0)
        res = val / std_out
        optrs = out_ptr + m_idx * K + j
        tl.store(optrs, res, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)

        # Reference reduces along dim=self.dim. Kernel reduces along dim 0.
        # For the tested case dim==0 and x is 2D (M, K). For dim==1 we transpose
        # so the reduction axis becomes axis 0.
        if self.dim == 0:
            M_int = int(x.shape[0])
            K_int = int(x.shape[1])
            x_work = x
            transposed = False
        else:
            x_work = x.t().contiguous()
            M_int = int(x_work.shape[0])
            K_int = int(x_work.shape[1])
            transposed = True

        if self.unbiased:
            n_unbiased = float(M_int) / float(M_int - 1) if M_int > 1 else 1.0
        else:
            n_unbiased = 1.0

        M_TILE = min(triton.next_power_of_2(max(M_int, 1)), 1024)
        grid = (K_int,)
        _std_div_kernel[(grid,)](
            x_work, out,
            M_int, K_int, n_unbiased,
            M_TILE=M_TILE,
        )

        if transposed:
            out = out.t()
        return out

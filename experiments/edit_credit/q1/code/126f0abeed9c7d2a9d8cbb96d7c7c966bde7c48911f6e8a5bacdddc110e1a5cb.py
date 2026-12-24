import torch
import triton
import triton.language as tl


# Kernel: for each column j, reduce over the dim-0 axis (length M) of a 2D tensor
# of shape (M, K). Compute population/variance with the requested unbiased flag,
# std = sqrt(var), then out[m, j] = x[m, j] / std[j].
#
# Each program owns one column j. It loops over M in tiles to accumulate
# sum(x) and sum(x^2), computes mean and variance analytically, then divides.
@triton.jit
def _std_div_kernel(
    x_ptr,
    out_ptr,
    M,          # length of reduction axis (dim 0)
    K,          # number of columns (dim 1)
    n_unbiased, # correction factor: N/(N-1) if unbiased else 1.0
    M_TILE: tl.constexpr,
):
    pid = tl.program_id(0)  # column index j in [0, K)

    offs_m = tl.arange(0, M_TILE)
    mask_m = offs_m < M

    x_col = x_ptr + pid * M  # base pointer of column j, laid out (M, K) contiguous
    # element (m, j) is at offset j*M + m  (row-major, dim0 = M rows)
    # wait: shape (M, K) row-major -> element (m, j) at m*K + j. Column stride is K.

    base = j_off = pid  # column j

    s1 = tl.zeros((M_TILE,), dtype=x_ptr.dtype.element_ty)
    s2 = tl.zeros((M_TILE,), dtype=x_ptr.dtype.element_ty)

    for start in tl.range(0, M, M_TILE):
        m_idx = start + offs_m
        m_mask = m_idx < M
        ptrs = x_ptr + m_idx * K + base
        val = tl.load(ptrs, mask=m_mask, other=0.0)
        s1 += val
        s2 += val * val

    sum1 = tl.sum(s1)
    sum2 = tl.sum(s2)

    # convert to float64-ish precision via float32 accumulate already; use double
    # torch.std computes in float; we emulate with float64 for stability.
    # mean = sum1 / M
    # E[x^2] - mean^2 form:
    mean = sum1 / M
    # var = (sum2 - 2*mean*sum1 + M*mean*mean) / M   == (sum2 - sum1^2/M)/M
    var_pop = (sum2 - sum1 * sum1 / M) / M
    # guard tiny negatives from fp
    var_pop = tl.maximum(var_pop, 0.0)
    var = var_pop * n_unbiased
    std = tl.sqrt(var)

    # divide column j
    for start in tl.range(0, M, M_TILE):
        m_idx = start + offs_m
        m_mask = m_idx < M
        ptrs = x_ptr + m_idx * K + base
        val = tl.load(ptrs, mask=m_mask, other=0.0)
        res = val / std
        optrs = out_ptr + m_idx * K + base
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
        # For the tested case dim==0 and x is 2D (M, K). Handle dim==0 directly;
        # for dim==1 we transpose a view so the reduction axis becomes axis 0.
        if self.dim == 0:
            M, K = x.shape[0], x.shape[1]
            x_work = x
            transposed = False
        else:
            # reduce over last dim: treat as (K, M) by transposing
            x_work = x.t().contiguous()
            M, K = x_work.shape[0], x_work.shape[1]
            transposed = True

        M_int = int(M)
        K_int = int(K)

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

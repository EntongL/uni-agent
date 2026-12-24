import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan_to_num_kernel(
    X, Y, OUT,
    M, N, K,
    stride_xb, stride_xm, stride_xk,
    stride_yb, stride_ykn, stride_yn,
    stride_ob, stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_MN: tl.constexpr,
    POS_INF_VAL: tl.constexpr, NEG_INF_VAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_base = X + pid_b * stride_xb
    y_base = Y + pid_b * stride_yb

    # x[b]: (M, K)  element (m,k) at x_base + m*stride_xm + k*stride_xk
    x_ptrs = x_base + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    # y[b]: (K, N)  element (k,n) at y_base + k*stride_ykn + n*stride_yn
    y_ptrs = y_base + rk[:, None] * stride_ykn + rn[None, :] * stride_yn

    acc = tl.zeros((BM, BN), dtype=OUT.dtype.element_ty)
    if EVEN_K:
        for _ in tl.range(0, K, BK):
            a = tl.load(x_ptrs)
            b = tl.load(y_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BK * stride_xk
            y_ptrs += BK * stride_ykn
    else:
        for k0 in tl.range(0, K, BK):
            kmask = (k0 + rk) < K
            a = tl.load(x_ptrs, mask=kmask[None, :], other=0.0)
            b = tl.load(y_ptrs, mask=kmask[:, None], other=0.0)
            acc = tl.dot(a, b, acc)
            x_ptrs += BK * stride_xk
            y_ptrs += BK * stride_ykn

    # nan_to_num: NaN -> 0, +inf -> POS_INF_VAL, -inf -> NEG_INF_VAL
    acc = tl.where(acc == float("inf"), POS_INF_VAL, acc)
    acc = tl.where(acc == float("-inf"), NEG_INF_VAL, acc)
    acc = tl.where(acc != acc, 0.0, acc)

    o_ptrs = OUT + pid_b * stride_ob + rm[:, None] * stride_om + rn[None, :] * stride_on
    if EVEN_MN:
        tl.store(o_ptrs, acc)
    else:
        omask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(o_ptrs, acc, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        BM = 128
        BN = 128
        BK = 64
        EVEN_K = (K % BK) == 0
        EVEN_MN = (M % BM == 0) and (N % BN == 0)

        POS = 3.4028234663852886e+38
        NEG = -3.4028234663852886e+38

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_nan_to_num_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN, BK=BK,
            EVEN_K=EVEN_K, EVEN_MN=EVEN_MN,
            POS_INF_VAL=POS, NEG_INF_VAL=NEG,
        )
        return out

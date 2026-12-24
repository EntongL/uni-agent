import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan_to_num_kernel(
    X, Y, OUT,
    M, N, K,
    stride_xb, stride_xm, stride_xk,
    stride_yb, stride_yn, stride_yk,   # y[b]: (K, N) -> stride_yk is over k (row), stride_yn is over n (col)
    stride_ob, stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    POS_INF_VAL: tl.constexpr, NEG_INF_VAL: tl.constexpr,
    DO_NAN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # pointers into x[b]: (M, K)
    x_base = X + pid_b * stride_xb
    y_base = Y + pid_b * stride_yb

    x_ptrs = x_base + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    # y[b] is (K, N): element (k, n) at y_base + k*stride_yk + n*stride_yn
    y_ptrs = y_base + rk[:, None] * stride_yk + rn[None, :] * stride_yn

    acc = tl.zeros((BM, BN), dtype=OUT.dtype.element_ty)
    if EVEN_K:
        for _ in tl.range(0, K, BK):
            a = tl.load(x_ptrs)
            b = tl.load(y_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BK * stride_xk
            y_ptrs += BK * stride_yk
    else:
        for k0 in tl.range(0, K, BK):
            kmask = (k0 + rk) < K
            a = tl.load(x_ptrs, mask=kmask[None, :], other=0.0)
            b = tl.load(y_ptrs, mask=kmask[:, None], other=0.0)
            acc = tl.dot(a, b, acc)
            x_ptrs += BK * stride_xk
            y_ptrs += BK * stride_yk

    # nan_to_num semantics: NaN -> 0, +inf -> POS_INF_VAL, -inf -> NEG_INF_VAL
    if DO_NAN:
        pos_inf_mask = (acc == float("inf"))
        neg_inf_mask = (acc == float("-inf"))
        acc = tl.where(pos_inf_mask, POS_INF_VAL, acc)
        acc = tl.where(neg_inf_mask, NEG_INF_VAL, acc)
        # NaN check: value != value
        nan_mask = (acc != acc)
        acc = tl.where(nan_mask, 0.0, acc)

    o_ptrs = OUT + pid_b * stride_ob + rm[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(o_ptrs, acc)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        B, M, K = x.shape          # x: (B, M, K)
        K2, N = y.shape[1], y.shape[2]  # y: (B, K, N)
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        # tile sizes
        BM = _next_pow2(triton.next_power_of_2(min(M, 128)))
        BM = max(BM, 16)
        BN = 128
        BK = 64
        # clamp to reasonable min block
        BM = max(16, min(BM, 128))
        BN = max(16, min(BN, 128))
        BK = max(16, min(BK, 64))

        EVEN_K = (K % BK) == 0

        dt = x.dtype
        if dt == torch.float32:
            finfo = torch.finfo(torch.float32)
            POS = float(finfo.max)
            NEG = float(finfo.min)
        elif dt == torch.float64:
            finfo = torch.finfo(torch.float64)
            POS = float(finfo.max)
            NEG = float(finfo.min)
        else:
            finfo = torch.finfo(torch.float32)
            POS = float(finfo.max)
            NEG = float(finfo.min)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_nan_to_num_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(2), y.stride(1),   # stride_yb, stride_yn(n col), stride_yk(k row)
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN, BK=BK,
            EVEN_K=EVEN_K,
            POS_INF_VAL=POS, NEG_INF_VAL=NEG,
            DO_NAN=True,
        )
        return out

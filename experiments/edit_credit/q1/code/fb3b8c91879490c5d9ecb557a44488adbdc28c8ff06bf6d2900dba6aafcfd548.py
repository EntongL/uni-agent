import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan_to_num_kernel(
    X, Y, OUT,
    M, N, K,
    stride_xb, stride_xm, stride_xk,
    stride_yb, stride_yn, stride_yk,
    stride_ob, stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    POS_INF_VAL: tl.constexpr, NEG_INF_VAL: tl.constexpr,
):
    # 3D grid: (num_pid_m * num_pid_n, B) with grouped ordering for L2 reuse
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)

    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    rm = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rn = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)

    x_base = X + pid_b * stride_xb
    y_base = Y + pid_b * stride_yb

    x_ptrs = x_base + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    y_ptrs = y_base + rk[:, None] * stride_yk + rn[None, :] * stride_yn

    acc = tl.zeros((BM, BN), dtype=OUT.dtype.element_ty)
    for k0 in tl.range(0, tl.cdiv(K, BK)):
        kmask = (k0 * BK + rk) < K
        a = tl.load(x_ptrs, mask=kmask[None, :], other=0.0)
        b = tl.load(y_ptrs, mask=kmask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK * stride_xk
        y_ptrs += BK * stride_yk

    # nan_to_num semantics: NaN -> 0, +inf -> POS_INF_VAL, -inf -> NEG_INF_VAL
    pos_inf_mask = (acc == float("inf"))
    neg_inf_mask = (acc == float("-inf"))
    acc = tl.where(pos_inf_mask, POS_INF_VAL, acc)
    acc = tl.where(neg_inf_mask, NEG_INF_VAL, acc)
    nan_mask = (acc != acc)
    acc = tl.where(nan_mask, 0.0, acc)

    o_ptrs = OUT + pid_b * stride_ob + rm[:, None] * stride_om + rn[None, :] * stride_on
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
        GROUP_M = 8

        # float32 sentinel replacement values matching torch.nan_to_num defaults
        POS = 3.4028234663852886e+38
        NEG = -3.4028234663852886e+38

        num_pid_m = triton.cdiv(M, BM)
        num_pid_n = triton.cdiv(N, BN)
        grid0 = num_pid_m * num_pid_n
        grid = (grid0, B)

        _bmm_nan_to_num_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(2), y.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
            POS_INF_VAL=POS, NEG_INF_VAL=NEG,
        )
        return out

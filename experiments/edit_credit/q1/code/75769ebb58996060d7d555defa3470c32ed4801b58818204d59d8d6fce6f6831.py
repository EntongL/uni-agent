import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan_to_num_kernel(
    X, Y, Out,
    M, N, K,
    stride_xb, stride_xm, stride_xk,
    stride_yb, stride_yk, stride_yn,
    stride_ob, stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    POSINF: tl.constexpr,
    NEGINF: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    x_ptrs = X + pid_b * stride_xb + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    y_ptrs = Y + pid_b * stride_yb + rk[:, None] * stride_yk + rn[None, :] * stride_yn

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    if EVEN_K:
        for _k in tl.range(0, K, BLOCK_K):
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(y_ptrs, mask=mask_n[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            y_ptrs += BLOCK_K * stride_yk
    else:
        for _k in tl.range(0, K, BLOCK_K):
            kmask = rk < K
            a = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
            b = tl.load(y_ptrs, mask=kmask[:, None] & mask_n[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K * stride_xk
            y_ptrs += BLOCK_K * stride_yk

    # nan_to_num: NaN -> 0, +inf -> POSINF, -inf -> NEGINF
    nan_mask = (acc != acc)
    posinf_mask = (acc == float("inf"))
    neginf_mask = (acc == float("-inf"))
    acc = tl.where(nan_mask, 0.0, acc)
    acc = tl.where(posinf_mask, POSINF, acc)
    acc = tl.where(neginf_mask, NEGINF, acc)

    out_ptrs = Out + pid_b * stride_ob + rm[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)

        # finfo for nan_to_num posinf/neginf (float32)
        finfo = torch.finfo(x.dtype)
        POSINF = float(finfo.max)
        NEGINF = float(finfo.min)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        EVEN_K = (K % BLOCK_K) == 0

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_nan_to_num_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            EVEN_K=EVEN_K,
            POSINF=POSINF, NEGINF=NEGINF,
        )
        return out

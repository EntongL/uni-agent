import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_nan_to_num_kernel(
    X, Y, OUT,
    M, N, K,
    stride_xb, stride_xm, stride_xk,
    stride_yb, stride_yk, stride_yn,
    stride_ob, stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)

    # 2D tiling over (M, N) with grouping for L2 reuse
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_am = (offs_m % 16) // 2
    offs_bn = (offs_n % 16) // 2

    x_base = X + b * stride_xb
    y_base = Y + b * stride_yb

    x_ptrs = x_base + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    y_ptrs = y_base + (offs_k[:, None] * stride_yk + offs_n[None, :] * stride_yn)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
            y_tile = tl.load(y_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            k_rem = K - _ * BLOCK_K
            kmask = offs_k < k_rem
            x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & kmask[None, :], other=0.0)
            y_tile = tl.load(y_ptrs, mask=kmask[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(x_tile, y_tile, acc, input_precision="ieee")
        x_ptrs += BLOCK_K * stride_xk
        y_ptrs += BLOCK_K * stride_yk

    # torch.nan_to_num defaults: nan->0.0, +inf->fmax, -inf->fmin(lowest)
    fmax = tl.cast(3.4028234663852886e+38, tl.float32)
    fmin = tl.cast(-3.4028234663852886e+38, tl.float32)
    is_nan = tl.math.isnan(acc)
    acc = tl.where(is_nan, tl.cast(0.0, tl.float32), acc)
    acc = tl.where(acc == tl.cast(float("inf"), tl.float32), fmax, acc)
    acc = tl.where(acc == tl.cast(float("-inf"), tl.float32), fmin, acc)

    out_base = OUT + b * stride_ob
    out_ptrs = out_base + (offs_m[:, None] * stride_om + offs_n[None, :] * stride_on)
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x, y):
        x3 = x.contiguous()
        y3 = y.contiguous()
        B, M, K = x3.shape
        _, Kd, N = y3.shape
        out = torch.empty((B, M, N), device=x3.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        GROUP_M = 8
        EVEN_K = (K % BLOCK_K == 0)

        num_pid_m = (M + BLOCK_M - 1) // BLOCK_M
        num_pid_n = (N + BLOCK_N - 1) // BLOCK_N
        grid = (num_pid_m * num_pid_n, B)

        _bmm_nan_to_num_kernel[grid](
            x3, y3, out,
            M, N, K,
            x3.stride(0), x3.stride(1), x3.stride(2),
            y3.stride(0), y3.stride(1), y3.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            EVEN_K=EVEN_K, GROUP_M=GROUP_M,
        )
        return out

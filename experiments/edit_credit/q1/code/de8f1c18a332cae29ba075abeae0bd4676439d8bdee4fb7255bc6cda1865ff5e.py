import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_tanh_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BIAS: tl.constexpr, BIAS_ptr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    if HAS_BIAS:
        bias = tl.load(BIAS_ptr + offs_n)
        acc = acc + bias[None, :]

    acc = tl.math.tanh(acc)

    c_ptrs = C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty))


@triton.jit
def _sort_rows_kernel(
    X_ptr, Y_ptr,
    M, N,
    stride_xm, stride_xn,
    stride_ym, stride_yn,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BN)
    mask = offs < N

    x = tl.load(X_ptr + pid * stride_xm + offs * stride_xn, mask=mask, other=0.0)

    for j in range(1, N):
        v = tl.where(offs == j, x, 0.0)
        v = tl.sum(v)
        smaller = tl.sum(tl.where(x < v, 1, 0))
        x = tl.where(offs == j, v, x)
        x = tl.where(offs == (j - 1), tl.minimum(x, v), x)

    tl.store(Y_ptr + pid * stride_ym + offs * stride_yn, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features

        w = self.weight
        b = self.bias
        w = w.t().contiguous()
        if b is not None:
            b = b.contiguous()
        else:
            b = torch.zeros(N, device=x.device, dtype=x.dtype)

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 128)
        BN = min(triton.next_power_of_2(N), 128)
        BK = min(triton.next_power_of_2(K), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _matmul_tanh_kernel[grid](
            x, w, y,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            y.stride(0), y.stride(1),
            BM=BM, BN=BN, BK=BK,
            HAS_BIAS=True, BIAS_ptr=b,
        )

        out = torch.empty_like(y)
        SBN = max(triton.next_power_of_2(N), 16)
        _sort_rows_kernel[(M,)](
            y, out,
            M, N,
            y.stride(0), y.stride(1),
            out.stride(0), out.stride(1),
            BN=SBN,
        )
        return out

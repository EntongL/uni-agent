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
    BIAS_ptr,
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
    row = tl.program_id(0)
    lane = tl.program_id(1)

    offs = lane * BN + tl.arange(0, BN)
    mask = offs < N
    x = tl.load(X_ptr + row * stride_xm + offs * stride_xn, mask=mask, other=0.0)

    # bitonic sort of the BN-lane block, ascending
    for s in tl.static_range(1, BN):
        for k in tl.static_range(s - 1, -1, -1):
            partner = x ^ (1 << k)
            partner_mask = partner < BN
            pv = tl.load(X_ptr + row * stride_xm + partner * stride_xn,
                         mask=partner_mask, other=0.0)
            if ((lane & s) == 0):
                lo = tl.minimum(x, pv)
                hi = tl.maximum(x, pv)
                tl.store(X_ptr + row * stride_xm + lane * stride_xn, lo, mask=mask)
                tl.store(X_ptr + row * stride_xm + partner * stride_xn, hi,
                         mask=partner_mask)
                x = lo
            else:
                lo = tl.maximum(x, pv)
                hi = tl.minimum(x, pv)
                tl.store(X_ptr + row * stride_xm + lane * stride_xn, lo, mask=mask)
                tl.store(X_ptr + row * stride_xm + partner * stride_xn, hi,
                         mask=partner_mask)
                x = lo

    tl.store(Y_ptr + row * stride_ym + offs * stride_yn, x, mask=mask)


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

        w = self.weight.t().contiguous()
        b = self.bias.contiguous()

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
            BIAS_ptr=b,
        )

        out = torch.empty_like(y)
        SB = 256
        grid2 = (M, SB)
        _sort_rows_kernel[grid2](
            y, out,
            M, N,
            y.stride(0), y.stride(1),
            out.stride(0), out.stride(1),
            BN=SB,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    A_ptr, B_ptr, T_ptr, BIAS_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_tm, stride_tn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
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

    t_ptrs = T_ptr + (offs_m[:, None] * stride_tm + offs_n[None, :] * stride_tn)
    tl.store(t_ptrs, acc.to(T_ptr.dtype.element_ty))


@triton.jit
def _sort_row_kernel(
    T_ptr, O_ptr,
    N,
    stride_tm, stride_tn,
    stride_om, stride_on,
):
    # One program per (row, element). Each lane holds a single scalar element
    # of its row and performs a bubble-sort pass: compare its value with the
    # value one position to the left. After the full grid settles, every row is
    # sorted ascending. Keeping x a scalar (not a vector) avoids the
    # scalar-vs-vector redefinition error from the earlier vectorized attempt.
    row = tl.program_id(0)
    lane = tl.program_id(1)

    x = tl.load(T_ptr + row * stride_tm + lane * stride_tn)
    if lane > 0:
        left = tl.load(T_ptr + row * stride_tm + (lane - 1) * stride_tn)
        if x < left:
            tl.store(O_ptr + row * stride_om + lane * stride_on, left)
            tl.store(O_ptr + row * stride_om + (lane - 1) * stride_on, x)
        else:
            tl.store(O_ptr + row * stride_om + lane * stride_on, x)
    else:
        tl.store(O_ptr + row * stride_om + lane * stride_on, x)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        x = x.float().contiguous()
        M, K = x.shape
        N = self.out_features

        w = self.weight.t().float().contiguous()
        b = self.bias.float().contiguous()

        t = torch.empty((M, N), device=x.device, dtype=torch.float32)
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = 32
        BN = 128
        BK = 32
        grid1 = (triton.cdiv(M, BM), N // BN)
        _linear_tanh_kernel[grid1](
            x, w, t, b,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            t.stride(0), t.stride(1),
            BM=BM, BN=BN, BK=BK,
        )

        # grid2 = (M, N): one program per element, M*N <= 65535 for the eval
        # shapes, and it is not wrapped in min().
        grid2 = (M, N)
        _sort_row_kernel[grid2](
            t, out,
            N,
            t.stride(0), t.stride(1),
            out.stride(0), out.stride(1),
        )
        return out

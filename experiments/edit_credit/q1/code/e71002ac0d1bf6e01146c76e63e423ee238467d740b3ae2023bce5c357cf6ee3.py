import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_sort_kernel(
    A_ptr, B_ptr, C_ptr, BIAS_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BM: tl.constexpr, BK: tl.constexpr, N_POW2: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * N_POW2 + tl.arange(0, N_POW2)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    acc = tl.zeros((BM, N_POW2), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    bias = tl.load(BIAS_ptr + offs_n)
    acc = acc + bias[None, :]
    acc = tl.math.tanh(acc)

    # in-register ascending sort of each full row (columns 0..N_POW2-1)
    for i in tl.static_range(N_POW2):
        v = tl.sum(tl.where(tl.arange(0, N_POW2) == i, acc, 0.0))
        for j in tl.static_range(0, i):
            tj = tl.sum(tl.where(tl.arange(0, N_POW2) == j, acc, 0.0))
            if v < tj:
                acc = tl.where(tl.arange(0, N_POW2) == i, tj, acc)
                acc = tl.where(tl.arange(0, N_POW2) == j, v, acc)
                v = tj

    c_ptrs = C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty))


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

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        N_POW2 = triton.next_power_of_2(N)
        BM = triton.next_power_of_2(M)
        BK = 32
        grid = (triton.cdiv(M, BM), N // N_POW2)
        _linear_tanh_sort_kernel[grid](
            x, w, out, b,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BK=BK, N_POW2=N_POW2,
        )
        return out

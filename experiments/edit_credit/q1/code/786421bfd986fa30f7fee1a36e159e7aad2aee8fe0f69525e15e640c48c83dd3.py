import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_elu_hardshrink_kernel(
    Xp, Wp, Bp, C,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    x_ptrs = Xp + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = Wp + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    bvec = tl.load(Bp + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bvec[None, :]

    # Fused ELU (natural log) then hardshrink, in fp32.
    y = tl.where(acc > 0.0, acc, tl.exp(acc) - 1.0)
    y = tl.where((y > 0.5) | (y < -0.5), y, 0.0)

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, y.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1 / in_features ** 0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x2 = x.contiguous()
        M, K = x2.shape
        W = self.weight.contiguous()
        B = self.bias.contiguous()
        N = self.out_features
        C = torch.empty((M, N), device=x2.device, dtype=x2.dtype)

        BM = 64
        BN = 64
        BK = 32
        GROUP_M = 8
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_elu_hardshrink_kernel[grid](
            x2, W, B, C,
            M, N, K,
            x2.stride(0), x2.stride(1),
            W.stride(0), W.stride(1),
            C.stride(0), C.stride(1),
            BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
        )
        return C

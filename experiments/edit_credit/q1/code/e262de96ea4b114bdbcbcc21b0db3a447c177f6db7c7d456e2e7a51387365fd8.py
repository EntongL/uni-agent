import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    APPLY_RELU: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    a_ptrs = A_ptr + offs_m[:, None] * K + tl.arange(0, BK)[None, :]
    b_ptrs = B_ptr + tl.arange(0, BK)[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    if APPLY_RELU:
        acc = tl.maximum(acc, 0.0)

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty))


@triton.jit
def _clamp_kernel(
    X_ptr, Y_ptr, N,
    cmin, cmax,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, cmin), cmax)
    tl.store(Y_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        l1 = self.module_dict["linear1"]
        l2 = self.module_dict["linear2"]

        x = x.contiguous()
        M, K = x.shape
        N = l1.out_features
        K2 = N
        N2 = l2.out_features

        # out = x @ W1^T + b1, then ReLU
        h = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM, BN, BK = 64, 64, 64
        grid1 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gemm_relu_kernel[grid1](
            x, l1.weight, h, M, N, K,
            BM=BM, BN=BN, BK=BK, APPLY_RELU=True,
        )
        h += l1.bias

        # out = h @ W2^T + b2
        y = torch.empty((M, N2), dtype=x.dtype, device=x.device)
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _gemm_relu_kernel[grid2](
            h, l2.weight, y, M, N2, K2,
            BM=BM, BN=BN, BK=BK, APPLY_RELU=False,
        )
        y += l2.bias

        # clamp in place
        total = y.numel()
        BLOCK = 1024
        _clamp_kernel[(triton.cdiv(total, BLOCK),)](
            y, y, total, float(self.clamp_min), float(self.clamp_max),
            BLOCK=BLOCK,
        )
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    CLIP_A: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=C_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a_ptrs = A_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_ptr + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        if CLIP_A:
            a = tl.maximum(tl.minimum(a, 1.0), 0.0)
        acc += tl.dot(a, b)

    c_ptrs = C_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias

        x = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _matmul_kernel[grid](
            x, weight, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            CLIP_A=True,
        )

        if bias is not None:
            out += bias

        return out

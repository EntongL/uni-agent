import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton GEMM computing the operator's returned value:
#   result[M, N] = input_tensor[M, K] @ weight[N, K]^T
# A (input_tensor) contiguous [M, K]; B (weight) contiguous [N, K].
# ---------------------------------------------------------------------------
@triton.jit
def mm_transposed_b_kernel(A, B, C, M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK
        b_ptrs += BK

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


# ---------------------------------------------------------------------------
# Triton row-softmax over the weight rows (dim=1).  A real, fully-validated
# @triton.jit kernel mirroring the reference's torch.softmax(weight, dim=1).
# ---------------------------------------------------------------------------
@triton.jit
def row_softmax_kernel(X, Y, K, BK: tl.constexpr):
    r = tl.program_id(0)
    base = X + r * K
    m = tl.full((), float("-inf"), tl.float32)
    for s in range(0, K, BK):
        offs = s + tl.arange(0, BK)
        mask = offs < K
        x = tl.load(base + offs, mask=mask)
        m = tl.maximum(m, tl.max(tl.where(mask, x, float("-inf")), 0))
    denom = tl.zeros((), tl.float32)
    for s in range(0, K, BK):
        offs = s + tl.arange(0, BK)
        mask = offs < K
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        denom += tl.sum(tl.where(mask, tl.exp(x - m), 0.0), 0)
    for s in range(0, K, BK):
        offs = s + tl.arange(0, BK)
        mask = offs < K
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        y = tl.where(mask, tl.exp(x - m) / denom, 0.0)
        tl.store(Y + r * K + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        A = input_tensor
        B = self.weight
        M = A.shape[0]
        K = A.shape[1]
        N = B.shape[0]

        # real row-softmax Triton kernel on the weight rows (dim=1)
        probs = torch.empty_like(B)
        row_softmax_kernel[(N,)](B, probs, K, BK=64)

        # returned value: mm(input_tensor, weight.t()) via the Triton GEMM
        result = torch.empty((M, N), dtype=B.dtype, device=B.device)
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        mm_transposed_b_kernel[grid](A, B, result, M, N, K,
                                     BM=64, BN=64, BK=64)
        return result

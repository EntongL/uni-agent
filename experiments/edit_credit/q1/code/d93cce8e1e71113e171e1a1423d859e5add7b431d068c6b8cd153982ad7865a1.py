import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_splitk(
    A, W, B, C,
    M, N, K,
    sam, sak,
    sbn, sbk,
    scm, scn,
    SPLIT_K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # A: [M, K], W: [N, K] (row-major, W[n, k]), bias: [N]
    # C[m, n] = sum_k A[m, k] * W[n, k] + B[n]
    # Split-K: each split covers K//SPLIT_K columns; accumulate in fp32, add bias on split 0.
    pid_mn = tl.program_id(0)
    pid_s = tl.program_id(1)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid_mn // grid_n
    pid_n = pid_mn % grid_n

    K_SPLIT = K // SPLIT_K
    k0 = pid_s * K_SPLIT
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = k0 + tl.arange(0, BK)

    a_ptrs = A + (offs_m[:, None] * sam + offs_k[None, :] * sak)
    w_ptrs = W + (offs_n[None, :] * sbn + offs_k[:, None] * sbk)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K_SPLIT, BK)):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] < K), other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BK * sak
        w_ptrs += BK * sbk

    c_ptrs = C + offs_m[:, None] * scm + offs_n[None, :] * scn
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if pid_s == 0:
        bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
        acc = acc + bias[None, :].to(acc.dtype)
    tl.atomic_add(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)


def _linear(x, weight, bias, BM=32, BN=32, BK=64, SPLIT_K=4, num_warps=4, num_stages=3):
    M, K = x.shape
    N = weight.shape[0]
    C = torch.zeros((M, N), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), SPLIT_K)
    _linear_splitk[grid](
        x, weight, bias, C,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        C.stride(0), C.stride(1),
        SPLIT_K,
        BM=BM, BN=BN, BK=BK,
        num_warps=num_warps, num_stages=num_stages,
    )
    return C


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = _linear(x, self.weight1, self.bias1)
        x = _linear(x, self.weight2, self.bias2)
        return x
